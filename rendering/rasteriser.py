"""
rendering/rasteriser.py

Differentiable 3D Gaussian Rasteriser

Implements the alpha-compositing tile-based rasterisation from
Kerbl et al. 2023 "3D Gaussian Splatting for Real-Time Radiance
Field Rendering" in pure PyTorch.

Why PyTorch instead of CUDA kernels?
  The original 3DGS uses hand-written CUDA kernels (diff-gaussian-rasterization)
  for GPU-accelerated tile-based rasterisation. For this project we implement
  a pure PyTorch version that:
  1. Runs without CUDA extension compilation
  2. Is fully differentiable via autograd
  3. Is inspectable and debuggable
  4. Demonstrates understanding of the algorithm

  Production systems (like Bosch's 3DGEER) use the CUDA kernels. The
  algorithm is identical — only the execution backend differs.

Camera model:
  Standard pinhole camera with:
  - Intrinsic matrix K = [[fx,0,cx],[0,fy,cy],[0,0,1]]
  - Extrinsic: rotation R (3x3) and translation t (3,)
  - Image dimensions: H x W

Rendering pipeline:
  1. Transform Gaussian positions to camera space
  2. Cull Gaussians outside frustum
  3. Project to 2D screen space (means + covariance)
  4. Sort by depth (back-to-front)
  5. Alpha-composite in front-to-back order
  6. Output: (H, W, 3) RGB image tensor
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
    Pinhole camera model.

    Supports the standard perspective camera used in most driving datasets.
    For fisheye cameras (as in Bosch 3DGEER), the projection step would
    be replaced with a radial distortion model.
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
        """Create camera looking from position toward target."""
        z = (position - target)
        z = z / (np.linalg.norm(z) + 1e-8)
        x = np.cross(up, z)
        x = x / (np.linalg.norm(x) + 1e-8)
        y = np.cross(z, x)

        R = np.stack([x, y, z], axis=0)  # (3, 3) world-to-camera
        t = -R @ position                 # (3,)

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


def render_gaussians(
    scene:   "GaussianScene",  # type: ignore
    camera:  Camera,
    bg_colour: torch.Tensor = None,
) -> dict:
    """
    Render a 3D Gaussian scene from a camera viewpoint.

    This implements the core 3DGS rendering algorithm:
    project → sort → alpha-composite → accumulate colour

    Args:
        scene:      GaussianScene with N Gaussians
        camera:     Camera viewpoint
        bg_colour:  (3,) background colour (default: white)

    Returns:
        dict with keys: image (H, W, 3), depth (H, W), alpha (H, W),
                        n_rendered (int), radii (N,)
    """
    device = scene.device
    H, W   = camera.height, camera.width

    if bg_colour is None:
        bg_colour = torch.ones(3, device=device)

    # ── Step 1: Project all Gaussians ────────────────────────────────────
    proj    = scene.project_to_2d(camera)
    means2d = proj["means2d"]   # (N, 2)
    cov2d   = proj["cov2d"]     # (N, 2, 2)
    depths  = proj["depths"]    # (N,)
    valid   = proj["valid"]     # (N,) bool

    opacity = scene.get_opacity().squeeze(1)   # (N,)
    colours = scene.get_colour()               # (N, 3)

    # ── Step 2: Cull Gaussians outside image bounds ───────────────────────
    # Compute 2D bounding radius from covariance eigenvalues
    trace   = cov2d[:, 0, 0] + cov2d[:, 1, 1]
    det     = cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]
    disc    = torch.clamp(trace ** 2 / 4 - det, min=0)
    lambda1 = trace / 2 + torch.sqrt(disc)
    radii   = 3.0 * torch.sqrt(torch.clamp(lambda1, min=0))  # 3-sigma radius

    in_x = (means2d[:, 0] + radii > 0) & (means2d[:, 0] - radii < W)
    in_y = (means2d[:, 1] + radii > 0) & (means2d[:, 1] - radii < H)
    valid = valid & in_x & in_y & (opacity > 1e-4)

    n_rendered = int(valid.sum().item())
    if n_rendered == 0:
        return {
            "image":      bg_colour.unsqueeze(0).unsqueeze(0).expand(H, W, 3),
            "depth":      torch.zeros(H, W, device=device),
            "alpha":      torch.zeros(H, W, device=device),
            "n_rendered": 0,
            "radii":      radii,
        }

    # ── Step 3: Sort valid Gaussians by depth (front to back) ────────────
    valid_idx = torch.where(valid)[0]
    sort_idx  = torch.argsort(depths[valid_idx])
    sorted_idx = valid_idx[sort_idx]

    m2d_s = means2d[sorted_idx]     # (M, 2)
    c2d_s = cov2d[sorted_idx]       # (M, 2, 2)
    op_s  = opacity[sorted_idx]     # (M,)
    col_s = colours[sorted_idx]     # (M, 3)
    dep_s = depths[sorted_idx]      # (M,)

    # ── Step 4: Alpha composite onto image ────────────────────────────────
    # Efficient vectorised rasterisation using Gaussian splat kernels
    image = bg_colour.clone().unsqueeze(0).unsqueeze(0).expand(H, W, 3).clone()
    depth = torch.zeros(H, W, device=device)
    alpha = torch.zeros(H, W, device=device)

    # Process Gaussians in batches for memory efficiency
    BATCH = 512
    M     = sorted_idx.shape[0]

    # Coordinate grids
    y_grid, x_grid = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing="ij",
    )  # both (H, W)

    remaining_T = torch.ones(H, W, device=device)  # transmittance

    for b_start in range(0, M, BATCH):
        b_end   = min(b_start + BATCH, M)
        b_means = m2d_s[b_start:b_end]    # (B, 2)
        b_cov   = c2d_s[b_start:b_end]    # (B, 2, 2)
        b_op    = op_s[b_start:b_end]     # (B,)
        b_col   = col_s[b_start:b_end]    # (B, 3)
        b_dep   = dep_s[b_start:b_end]    # (B,)
        B       = b_end - b_start

        # Inverse covariance for Gaussian kernel
        det_2d = (b_cov[:, 0, 0] * b_cov[:, 1, 1] -
                  b_cov[:, 0, 1] * b_cov[:, 1, 0])
        det_2d = torch.clamp(det_2d, min=1e-6)

        inv_cov = torch.zeros_like(b_cov)
        inv_cov[:, 0, 0] =  b_cov[:, 1, 1] / det_2d
        inv_cov[:, 1, 1] =  b_cov[:, 0, 0] / det_2d
        inv_cov[:, 0, 1] = -b_cov[:, 0, 1] / det_2d
        inv_cov[:, 1, 0] = -b_cov[:, 1, 0] / det_2d

        # Compute Gaussian kernel at each pixel for each splat in batch
        dx = x_grid.unsqueeze(-1) - b_means[:, 0].unsqueeze(0).unsqueeze(0)  # (H,W,B)
        dy = y_grid.unsqueeze(-1) - b_means[:, 1].unsqueeze(0).unsqueeze(0)

        # Mahalanobis distance: [dx dy] · Σ⁻¹ · [dx dy]ᵀ
        a = inv_cov[:, 0, 0].view(1, 1, B)
        b_ = inv_cov[:, 0, 1].view(1, 1, B)
        c = inv_cov[:, 1, 1].view(1, 1, B)
        power = -0.5 * (a * dx**2 + 2 * b_ * dx * dy + c * dy**2)  # (H,W,B)
        power = torch.clamp(power, max=0)

        gaussian_weight = b_op.view(1, 1, B) * torch.exp(power)     # (H,W,B)
        alpha_per_splat  = gaussian_weight * remaining_T.unsqueeze(-1)

        # Accumulate colour: C = Σ α_i · T_i · c_i
        colour_contrib = alpha_per_splat.unsqueeze(-1) * b_col.view(1, 1, B, 3)
        image         += colour_contrib.sum(dim=2)   # (H,W,3)
        image          = torch.clamp(image, 0, 1)

        # Depth: weighted average by alpha
        depth_contrib  = (alpha_per_splat * b_dep.view(1, 1, B)).sum(dim=2)
        depth         += depth_contrib

        # Update transmittance T = Π(1 - α_i)
        remain_update  = (1 - gaussian_weight).prod(dim=2)
        remaining_T   *= remain_update

        alpha = 1 - remaining_T

    return {
        "image":      image,           # (H, W, 3)
        "depth":      depth,           # (H, W)
        "alpha":      alpha,           # (H, W)
        "n_rendered": n_rendered,
        "radii":      radii,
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
