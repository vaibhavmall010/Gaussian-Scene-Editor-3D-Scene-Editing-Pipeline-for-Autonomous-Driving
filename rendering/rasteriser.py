"""
rendering/rasteriser.py

Differentiable, tile-based 3D Gaussian rasteriser in pure PyTorch.

Implements the rendering algorithm of Kerbl et al. 2023, "3D Gaussian
Splatting for Real-Time Radiance Field Rendering", without CUDA kernels.

Why PyTorch instead of CUDA kernels?
  The reference implementation (diff-gaussian-rasterization) uses hand-written
  CUDA kernels. This version:
  1. Runs on any CPU, without compiling a CUDA extension
  2. Is fully differentiable via autograd
  3. Is easy to inspect and debug step by step
  It follows the same algorithm (project, cull, tile, sort, composite) and is
  much slower than the CUDA kernels.

Camera model:
  Pinhole camera in the OpenCV convention: x right, y down, z forward
  (points in front of the camera have positive depth).
  - Intrinsics fx, fy, cx, cy
  - Extrinsics: world-to-camera rotation R (3x3) and translation t (3,)

Rendering pipeline:
  1. Project every Gaussian to a 2D mean and 2D covariance (EWA splatting)
  2. Cull Gaussians behind the camera, outside the image or nearly transparent
  3. Sort the remaining Gaussians front to back by depth
  4. Split the image into TILE x TILE pixel tiles and assign each Gaussian to
     every tile its 3-sigma ellipse overlaps
  5. For each tile, alpha-composite its depth-sorted Gaussians front to back:
         C = sum_i c_i * a_i * T_i + T_final * background,
         T_i = prod_{j<i} (1 - a_j)
     with a_i clamped to 0.99 and contributions below 1/255 ignored, as in
     the paper. A tile stops early once every pixel is fully covered.
  6. Output: (H, W, 3) RGB image, plus depth and alpha maps
"""

import logging
import math
import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("RASTER")


@dataclass
class Camera:
    """
    Pinhole camera model (OpenCV convention: x right, y down, z forward).

    Supports the standard perspective camera used in most driving datasets.
    Fisheye cameras would need a distortion model in the projection step.
    """
    fx: float           # focal length x (pixels)
    fy: float           # focal length y (pixels)
    cx: float           # principal point x
    cy: float           # principal point y
    width:  int         # image width (pixels)
    height: int         # image height (pixels)
    R: torch.Tensor     # (3, 3) world-to-camera rotation
    t: torch.Tensor     # (3,) world-to-camera translation

    @classmethod
    def from_lookat(cls, position: np.ndarray, target: np.ndarray,
                    up: np.ndarray, fx: float, fy: float,
                    width: int, height: int) -> "Camera":
        """Create a camera at `position` looking toward `target`.

        Builds the world-to-camera rotation in the OpenCV convention used by
        GaussianScene.project_to_2d: rows are the camera's right, down and
        forward axes, so points in front of the camera get positive depth and
        image y grows downward.
        """
        position = np.asarray(position, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        up = np.asarray(up, dtype=np.float64)

        forward = target - position
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        right = np.cross(forward, up)
        right = right / (np.linalg.norm(right) + 1e-8)
        down = np.cross(forward, right)

        R = np.stack([right, down, forward], axis=0)  # (3, 3) world-to-camera
        t = -R @ position                              # (3,)

        return cls(
            fx=fx, fy=fy,
            cx=width / 2, cy=height / 2,
            width=width, height=height,
            R=torch.from_numpy(R.astype(np.float32)),
            t=torch.from_numpy(t.astype(np.float32)),
        )

    def to(self, device: str) -> "Camera":
        self.R = self.R.to(device)
        self.t = self.t.to(device)
        return self


TILE = 16                 # tile size in pixels, as in the reference implementation
ALPHA_MAX = 0.99          # per-splat opacity clamp (Kerbl et al. 2023)
ALPHA_MIN = 1.0 / 255.0   # ignore contributions that cannot change a pixel
T_EPS = 1e-4              # stop a tile once transmittance drops below this
CHUNK = 1024              # Gaussians composited per step inside a tile


def _composite_tile(px, py, means, inv_a, inv_b, inv_c, opac, cols, deps):
    """
    Alpha-composite depth-sorted splats over the pixels of one tile.

    Args:
        px, py: (P,) pixel-centre coordinates of the tile
        means:  (K, 2) 2D means, sorted front to back
        inv_a, inv_b, inv_c: (K,) entries of the inverse 2D covariance
        opac:   (K,) opacities
        cols:   (K, 3) colours
        deps:   (K,) depths

    Returns:
        colour (P, 3), depth (P,), final transmittance (P,)
    """
    P = px.shape[0]
    device = px.device
    colour = torch.zeros(P, 3, device=device)
    depth = torch.zeros(P, device=device)
    T = torch.ones(P, device=device)

    K = means.shape[0]
    for start in range(0, K, CHUNK):
        end = min(start + CHUNK, K)
        dx = px.unsqueeze(1) - means[start:end, 0].unsqueeze(0)   # (P, k)
        dy = py.unsqueeze(1) - means[start:end, 1].unsqueeze(0)
        power = -0.5 * (inv_a[start:end] * dx * dx
                        + 2.0 * inv_b[start:end] * dx * dy
                        + inv_c[start:end] * dy * dy)
        power = torch.clamp(power, max=0.0)
        alpha = torch.clamp(opac[start:end] * torch.exp(power), max=ALPHA_MAX)
        alpha = alpha * (alpha >= ALPHA_MIN)

        # Exclusive cumulative product: transmittance in front of each splat,
        # continuing from the transmittance left by earlier chunks.
        one_minus = 1.0 - alpha
        cum = torch.cumprod(one_minus, dim=1)
        T_before = T.unsqueeze(1) * torch.cat(
            [torch.ones(P, 1, device=device), cum[:, :-1]], dim=1)
        weight = alpha * T_before                                  # (P, k)

        colour = colour + weight @ cols[start:end]
        depth = depth + weight @ deps[start:end]
        T = T * cum[:, -1]

        if bool((T < T_EPS).all()):
            break

    return colour, depth, T


def render_gaussians(
    scene:   "GaussianScene",  # type: ignore
    camera:  Camera,
    bg_colour: torch.Tensor = None,
    tile_size: int = TILE,
) -> dict:
    """
    Render a 3D Gaussian scene from a camera viewpoint with tile-based
    rasterisation.

    Args:
        scene:      GaussianScene with N Gaussians
        camera:     Camera viewpoint
        bg_colour:  (3,) background colour (default: white)
        tile_size:  tile edge length in pixels (default 16)

    Returns:
        dict with keys: image (H, W, 3), depth (H, W), alpha (H, W),
                        n_rendered (int), radii (N,), n_tiles (int),
                        tile_assignments (int, Gaussian-tile pairs)
    """
    device = scene.device
    H, W = camera.height, camera.width

    if bg_colour is None:
        bg_colour = torch.ones(3, device=device)
    bg_colour = bg_colour.to(device)

    # Step 1: project all Gaussians
    proj = scene.project_to_2d(camera)
    means2d = proj["means2d"]   # (N, 2)
    cov2d = proj["cov2d"]       # (N, 2, 2)
    depths = proj["depths"]     # (N,)
    valid = proj["valid"]       # (N,) bool

    opacity = scene.get_opacity().squeeze(1)   # (N,)
    colours = scene.get_colour()               # (N, 3)

    # Step 2: cull Gaussians outside the image, using the 3-sigma radius of
    # the larger eigenvalue of the 2D covariance
    trace = cov2d[:, 0, 0] + cov2d[:, 1, 1]
    det = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    disc = torch.clamp(trace ** 2 / 4 - det, min=0)
    lambda1 = trace / 2 + torch.sqrt(disc)
    radii = 3.0 * torch.sqrt(torch.clamp(lambda1, min=0))

    in_x = (means2d[:, 0] + radii > 0) & (means2d[:, 0] - radii < W)
    in_y = (means2d[:, 1] + radii > 0) & (means2d[:, 1] - radii < H)
    valid = valid & in_x & in_y & (opacity > 1e-4)

    n_tiles_x = math.ceil(W / tile_size)
    n_tiles_y = math.ceil(H / tile_size)

    n_rendered = int(valid.sum().item())
    if n_rendered == 0:
        return {
            "image":      bg_colour.view(1, 1, 3).expand(H, W, 3).clone(),
            "depth":      torch.zeros(H, W, device=device),
            "alpha":      torch.zeros(H, W, device=device),
            "n_rendered": 0,
            "radii":      radii,
            "n_tiles":    n_tiles_x * n_tiles_y,
            "tile_assignments": 0,
        }

    # Step 3: sort the remaining Gaussians front to back
    valid_idx = torch.where(valid)[0]
    sorted_idx = valid_idx[torch.argsort(depths[valid_idx])]

    m2d = means2d[sorted_idx]       # (M, 2)
    c2d = cov2d[sorted_idx]         # (M, 2, 2)
    op = opacity[sorted_idx]        # (M,)
    col = colours[sorted_idx]       # (M, 3)
    dep = depths[sorted_idx]        # (M,)
    rad = radii[sorted_idx].detach()

    det_2d = torch.clamp(c2d[:, 0, 0] * c2d[:, 1, 1] - c2d[:, 0, 1] * c2d[:, 1, 0], min=1e-6)
    inv_a = c2d[:, 1, 1] / det_2d
    inv_b = -c2d[:, 0, 1] / det_2d
    inv_c = c2d[:, 0, 0] / det_2d

    # Step 4: tile range covered by each Gaussian's 3-sigma bounding box
    m_det = m2d.detach()
    tx0 = torch.clamp(torch.floor((m_det[:, 0] - rad) / tile_size), 0, n_tiles_x - 1).long()
    tx1 = torch.clamp(torch.floor((m_det[:, 0] + rad) / tile_size), 0, n_tiles_x - 1).long()
    ty0 = torch.clamp(torch.floor((m_det[:, 1] - rad) / tile_size), 0, n_tiles_y - 1).long()
    ty1 = torch.clamp(torch.floor((m_det[:, 1] + rad) / tile_size), 0, n_tiles_y - 1).long()

    image = torch.zeros(H, W, 3, device=device)
    depth = torch.zeros(H, W, device=device)
    alpha = torch.zeros(H, W, device=device)
    tile_assignments = 0

    # Step 5: composite each tile independently
    for ty in range(n_tiles_y):
        y0, y1 = ty * tile_size, min((ty + 1) * tile_size, H)
        rows = (ty0 <= ty) & (ty1 >= ty)
        for tx in range(n_tiles_x):
            x0, x1 = tx * tile_size, min((tx + 1) * tile_size, W)
            in_tile = rows & (tx0 <= tx) & (tx1 >= tx)
            idx = torch.where(in_tile)[0]          # stays front-to-back sorted
            tile_assignments += int(idx.numel())

            ys, xs = torch.meshgrid(
                torch.arange(y0, y1, device=device, dtype=torch.float32),
                torch.arange(x0, x1, device=device, dtype=torch.float32),
                indexing="ij",
            )
            px, py = xs.reshape(-1), ys.reshape(-1)

            if idx.numel() == 0:
                tile_col = bg_colour.view(1, 3).expand(px.shape[0], 3)
                tile_dep = torch.zeros(px.shape[0], device=device)
                tile_T = torch.ones(px.shape[0], device=device)
            else:
                tile_col, tile_dep, tile_T = _composite_tile(
                    px, py, m2d[idx], inv_a[idx], inv_b[idx], inv_c[idx],
                    op[idx], col[idx], dep[idx])
                tile_col = tile_col + tile_T.unsqueeze(1) * bg_colour.view(1, 3)

            h, w = y1 - y0, x1 - x0
            image[y0:y1, x0:x1] = tile_col.view(h, w, 3)
            depth[y0:y1, x0:x1] = tile_dep.view(h, w)
            alpha[y0:y1, x0:x1] = (1.0 - tile_T).view(h, w)

    return {
        "image":      image,           # (H, W, 3)
        "depth":      depth,           # (H, W)
        "alpha":      alpha,           # (H, W)
        "n_rendered": n_rendered,
        "radii":      radii,
        "n_tiles":    n_tiles_x * n_tiles_y,
        "tile_assignments": tile_assignments,
    }


def compute_loss(
    rendered: torch.Tensor,
    target:   torch.Tensor,
    lambda_dssim: float = 0.2,
) -> dict:
    """
    Compute photometric loss for 3DGS training.

    Loss = (1 - λ) * L1 + λ * (1 - SSIM)

    This is the loss from Kerbl et al. 2023 equation (7).
    L1 handles per-pixel accuracy; SSIM handles structural similarity.

    Args:
        rendered: (H, W, 3) rendered image
        target:   (H, W, 3) ground truth image
        lambda_dssim: weight for D-SSIM term (default 0.2 from paper)

    Returns:
        dict with total loss and components
    """
    l1_loss   = F.l1_loss(rendered, target)
    ssim_loss = 1 - compute_ssim(
        rendered.permute(2, 0, 1).unsqueeze(0),
        target.permute(2, 0, 1).unsqueeze(0),
    )
    total = (1 - lambda_dssim) * l1_loss + lambda_dssim * ssim_loss
    return {"total": total, "l1": l1_loss, "ssim": ssim_loss}


def compute_ssim(
    pred:   torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    C1: float = 0.01**2,
    C2: float = 0.03**2,
) -> torch.Tensor:
    """
    Structural Similarity Index (SSIM) — differentiable PyTorch implementation.

    SSIM measures perceptual similarity: luminance, contrast, and structure.
    Used in 3DGS training as a perceptual loss term alongside L1.

    Args:
        pred:   (B, C, H, W) predicted image
        target: (B, C, H, W) target image

    Returns:
        Scalar SSIM value in [0, 1]
    """
    channel = pred.shape[1]

    # Create Gaussian kernel
    gauss1d = torch.Tensor([
        math.exp(-(x - window_size // 2)**2 / (2 * 1.5**2))
        for x in range(window_size)
    ])
    gauss1d  = gauss1d / gauss1d.sum()
    kernel2d = torch.outer(gauss1d, gauss1d)
    kernel   = kernel2d.expand(channel, 1, window_size, window_size).to(pred.device)
    pad      = window_size // 2

    mu1    = F.conv2d(pred,   kernel, padding=pad, groups=channel)
    mu2    = F.conv2d(target, kernel, padding=pad, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred   * pred,   kernel, padding=pad, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad, groups=channel) - mu2_sq
    sigma12   = F.conv2d(pred   * target, kernel, padding=pad, groups=channel) - mu1_mu2

    ssim_map = (
        (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    ) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )
    return ssim_map.mean()
