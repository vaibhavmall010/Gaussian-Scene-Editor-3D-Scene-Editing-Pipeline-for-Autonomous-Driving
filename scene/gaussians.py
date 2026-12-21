"""
scene/gaussians.py

3D Gaussian Scene Representation

This module implements the core 3DGS (3D Gaussian Splatting) scene
representation from Kerbl et al. 2023, applied to a synthetic
autonomous-driving street scene.

What is a 3D Gaussian?
  A 3D Gaussian is a volumetric "splat" defined by:
  - Position μ ∈ R³: where the Gaussian is in 3D space
  - Covariance Σ ∈ R³ˣ³: shape and orientation (stored as scale s ∈ R³
    and rotation quaternion q ∈ R⁴ for unconstrained optimisation)
  - Opacity α ∈ [0,1]: how opaque the Gaussian is
  - Colour: spherical harmonic (SH) coefficients for view-dependent
    appearance — the colour changes as you view from different angles

Why Gaussians for autonomous driving?
  - Real-time rendering: sorted and alpha-composited as 2D ellipses
  - Explicit representation: each Gaussian has spatial extent
  - Differentiable: gradients flow through rasterisation to parameters
  - Scalable: reconstructed real driving scenes often use millions of
    Gaussians

Autonomous driving scene structure:
  A driving scene is decomposed into semantic layers:
  - Static background: road, sky, buildings (permanent Gaussians)
  - Dynamic objects: vehicles, pedestrians (per-frame Gaussians)
  Each layer can be edited independently — change weather (background),
  add/remove vehicles (dynamic), change road surface (static).
"""

import os
import logging
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("GS")

# Number of spherical harmonic coefficients per colour channel
# degree 0: 1 coeff (constant, view-independent)
# degree 1: 4 coefficients
# degree 3: 16 coefficients (full view-dependent colour)
SH_DEGREE = 1
SH_COEFFS = (SH_DEGREE + 1) ** 2  # = 4 for degree 1


@dataclass
class GaussianSceneConfig:
    """Configuration for a 3DGS driving scene."""
    n_gaussians:    int   = 50000      # Total number of Gaussians
    sh_degree:      int   = SH_DEGREE  # Spherical harmonic degree
    scene_scale:    float = 10.0       # Scale of the scene in metres
    near:           float = 1.0        # Near clipping plane (m); closer Gaussians would cover the whole image
    far:            float = 100.0      # Far clipping plane
    init_opacity:   float = 0.1        # Initial opacity before training
    init_scale:     float = 0.1        # Initial Gaussian scale (metres)


class GaussianScene(nn.Module):
    """
    3D Gaussian scene representation as an nn.Module.

    All parameters are learnable PyTorch tensors.
    In training, gradients flow back to all parameters simultaneously.
    In scene editing, selected parameter subsets are modified directly.

    Attributes:
        positions:   (N, 3) float32 — 3D centres of Gaussians
        scales:      (N, 3) float32 — log-scale of 3 axes (stored as log for positivity)
        rotations:   (N, 4) float32 — unit quaternion (w, x, y, z)
        opacities:   (N, 1) float32 — logit-opacity (sigmoid gives [0,1])
        sh_dc:       (N, 3) float32 — degree-0 SH (base colour)
        sh_rest:     (N, (SH_COEFFS-1)*3) float32 — higher-degree SH
        semantics:   (N, 512) float32 — CLIP feature per Gaussian (set after embedding)
        dino_feats:  (N, 384) float32 — DINOv2 feature per Gaussian (set after embedding)
        scene_layer: (N,) int64 — 0=background, 1=vehicle, 2=pedestrian, 3=sky
    """

    def __init__(self, config: GaussianSceneConfig, device: str = "cpu"):
        super().__init__()
        self.config = config
        self.device = device
        N = config.n_gaussians

        # ── Core Gaussian parameters (all learnable) ──────────────────────
        self.positions  = nn.Parameter(torch.zeros(N, 3))
        self.scales     = nn.Parameter(torch.log(torch.ones(N, 3) * config.init_scale))
        self.rotations  = nn.Parameter(torch.zeros(N, 4))
        self.opacities  = nn.Parameter(
            torch.logit(torch.ones(N, 1) * config.init_opacity)
        )
        self.sh_dc      = nn.Parameter(torch.zeros(N, 3))      # RGB base colour
        self.sh_rest    = nn.Parameter(torch.zeros(N, (SH_COEFFS - 1) * 3))

        # Initialise rotation to identity quaternion (w=1, x=y=z=0)
        with torch.no_grad():
            self.rotations[:, 0] = 1.0

        # ── Semantic features (not learnable — set by CLIP/DINO encoder) ──
        self.register_buffer("semantics",   torch.zeros(N, 512))   # CLIP dim
        self.register_buffer("dino_feats",  torch.zeros(N, 384))   # DINOv2 dim
        self.register_buffer("scene_layer", torch.zeros(N, dtype=torch.long))

        self.to(device)

    @property
    def n_gaussians(self) -> int:
        return self.positions.shape[0]

    def get_covariance(self) -> torch.Tensor:
        """
        Compute 3D covariance matrices from scale and rotation.

        Σ = R · S · Sᵀ · Rᵀ
        where S = diag(scale) and R is the rotation matrix from quaternion.

        Returns: (N, 3, 3) covariance matrices
        """
        s   = torch.exp(self.scales)        # (N, 3) — positive scales
        q   = self.rotations                # (N, 4) quaternion
        q   = q / (q.norm(dim=1, keepdim=True) + 1e-8)  # normalise

        # Convert quaternion to rotation matrix
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.stack([
            1 - 2*(y**2 + z**2),  2*(x*y - z*w),     2*(x*z + y*w),
            2*(x*y + z*w),        1 - 2*(x**2 + z**2), 2*(y*z - x*w),
            2*(x*z - y*w),        2*(y*z + x*w),     1 - 2*(x**2 + y**2),
        ], dim=1).reshape(-1, 3, 3)       # (N, 3, 3)

        S   = torch.diag_embed(s)         # (N, 3, 3) diagonal scale matrix
        RS  = torch.bmm(R, S)             # (N, 3, 3)
        cov = torch.bmm(RS, RS.transpose(1, 2))  # (N, 3, 3) = R·S·Sᵀ·Rᵀ
        return cov

    def get_opacity(self) -> torch.Tensor:
        """Return opacity in [0, 1] via sigmoid activation."""
        return torch.sigmoid(self.opacities)

    def get_colour(self, view_dir: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute RGB colour from spherical harmonic coefficients.

        Follows the 3DGS convention: colour = C0 * sh_dc + 0.5 (+ higher-order
        terms when a view direction is given), clamped to [0, 1]. This is the
        exact inverse of how colours are stored, sh_dc = (rgb - 0.5) / C0, so
        an RGB colour written into the scene renders as that colour.

        Args:
            view_dir: (N, 3) unit vectors from camera to each Gaussian

        Returns: (N, 3) RGB colours in [0, 1]
        """
        # DC component (degree 0) — view-independent base colour
        # SH coefficient C0 = 1/(2*sqrt(pi)) ≈ 0.282
        C0     = 0.28209479
        colour = C0 * self.sh_dc

        if view_dir is not None and self.config.sh_degree > 0:
            # Add degree-1 SH contributions (4 extra coeffs per channel)
            C1 = 0.48860251
            x, y, z = view_dir[:, 0], view_dir[:, 1], view_dir[:, 2]
            sh1 = self.sh_rest[:, :3]
            sh2 = self.sh_rest[:, 3:6]
            sh3 = self.sh_rest[:, 6:9]
            colour += C1 * (-y.unsqueeze(1) * sh1 +
                             z.unsqueeze(1) * sh2 -
                             x.unsqueeze(1) * sh3)

        return torch.clamp(colour + 0.5, 0.0, 1.0)  # sh_dc = 0 renders mid-grey

    def project_to_2d(self, camera: "Camera") -> dict:
        """
        Project 3D Gaussians to 2D screen-space ellipses.

        This is the core operation in 3DGS rendering. Each 3D Gaussian
        becomes a 2D Gaussian ellipse on screen. The 3D covariance Σ
        is projected using the Jacobian of the camera projection.

        Args:
            camera: Camera object with intrinsics and extrinsics

        Returns:
            dict with keys: means2d, cov2d, depths, valid_mask
        """
        N   = self.n_gaussians
        pos = self.positions  # (N, 3)

        # Transform to camera space
        R_cw = camera.R  # (3, 3) world-to-camera rotation
        t_cw = camera.t  # (3,) world-to-camera translation

        pos_cam = (R_cw @ pos.T).T + t_cw  # (N, 3)
        depths  = pos_cam[:, 2]             # (N,) z-depths

        # Only render Gaussians in front of camera
        valid = depths > self.config.near
        valid &= depths < self.config.far

        # Project to image plane (pinhole)
        fx, fy = camera.fx, camera.fy
        cx, cy = camera.cx, camera.cy
        x_2d   = pos_cam[:, 0] / (pos_cam[:, 2] + 1e-8) * fx + cx
        y_2d   = pos_cam[:, 1] / (pos_cam[:, 2] + 1e-8) * fy + cy
        means2d = torch.stack([x_2d, y_2d], dim=1)  # (N, 2)

        # Project 3D covariance to 2D with the local affine approximation of
        # EWA splatting (Zwicker et al., 2001), as used in 3DGS:
        # cov2d = J W cov3d W^T J^T, with J the Jacobian of the projection
        cov3d  = self.get_covariance()  # (N, 3, 3)
        # As in the reference implementation, clamp x/z and y/z to 1.3x the
        # field of view before building J, so Gaussians far outside the image
        # do not produce exploding 2D covariances.
        z_c    = pos_cam[:, 2] + 1e-8
        lim_x  = 1.3 * (camera.width / 2) / fx
        lim_y  = 1.3 * (camera.height / 2) / fy
        tx     = torch.clamp(pos_cam[:, 0] / z_c, -lim_x, lim_x) * z_c
        ty     = torch.clamp(pos_cam[:, 1] / z_c, -lim_y, lim_y) * z_c
        J      = torch.zeros(N, 2, 3, device=self.device)  # Jacobian
        J[:, 0, 0] = fx / z_c
        J[:, 0, 2] = -fx * tx / (z_c ** 2)
        J[:, 1, 1] = fy / z_c
        J[:, 1, 2] = -fy * ty / (z_c ** 2)

        R_cw_b = R_cw.unsqueeze(0).expand(N, -1, -1)  # (N, 3, 3)
        W      = torch.bmm(J, R_cw_b)                 # (N, 2, 3)
        cov2d  = torch.bmm(W, torch.bmm(cov3d, W.transpose(1, 2)))  # (N, 2, 2)

        # Add minimum variance for numerical stability
        cov2d[:, 0, 0] += 0.3
        cov2d[:, 1, 1] += 0.3

        return {"means2d": means2d, "cov2d": cov2d,
                "depths": depths, "valid": valid}

    def initialise_driving_scene(self, seed: int = 42):
        """
        Initialise a synthetic autonomous driving scene.

        Creates a structured point cloud of a typical street scene:
        - Road surface (flat, at y=0)
        - Sky dome (hemisphere above)
        - Buildings (vertical blocks on sides)
        - Vehicles (box clusters in road lanes)

        This replaces the COLMAP point cloud used in the original 3DGS paper
        when real driving data is not available.
        """
        rng = np.random.default_rng(seed)
        N   = self.config.n_gaussians
        s   = self.config.scene_scale

        positions = []
        colours   = []
        layers    = []

        # Road surface (40% of Gaussians)
        n_road = int(N * 0.40)
        road_x = rng.uniform(-s * 1.5, s * 1.5, n_road)
        road_z = rng.uniform(-s * 3,   s * 3,   n_road)
        road_y = rng.normal(0, 0.05, n_road)  # flat with slight noise
        road_c = np.column_stack([
            rng.uniform(0.30, 0.55, n_road),  # R: grey asphalt
            rng.uniform(0.30, 0.55, n_road),  # G
            rng.uniform(0.30, 0.55, n_road),  # B
        ])
        positions.append(np.column_stack([road_x, road_y, road_z]))
        colours.append(road_c)
        layers.extend([0] * n_road)  # background

        # Sky dome (20% of Gaussians)
        n_sky  = int(N * 0.20)
        theta  = rng.uniform(0, np.pi / 2, n_sky)
        phi    = rng.uniform(0, 2 * np.pi, n_sky)
        sky_x  = s * 5 * np.sin(theta) * np.cos(phi)
        sky_y  = s * 5 * np.cos(theta) + 5
        sky_z  = s * 5 * np.sin(theta) * np.sin(phi)
        sky_c  = np.column_stack([
            rng.uniform(0.4, 0.7, n_sky),   # R: blue sky
            rng.uniform(0.5, 0.8, n_sky),   # G
            rng.uniform(0.7, 1.0, n_sky),   # B
        ])
        positions.append(np.column_stack([sky_x, sky_y, sky_z]))
        colours.append(sky_c)
        layers.extend([3] * n_sky)  # sky

        # Buildings (20% of Gaussians)
        n_bld  = int(N * 0.20)
        bld_x  = rng.choice([-s * 0.8, s * 0.8], n_bld)
        bld_x += rng.uniform(-s * 0.3, s * 0.3, n_bld)
        bld_y  = rng.uniform(0, s * 1.5, n_bld)
        bld_z  = rng.uniform(-s * 2, s * 2, n_bld)
        bld_c  = np.column_stack([
            rng.uniform(0.6, 0.9, n_bld),
            rng.uniform(0.5, 0.8, n_bld),
            rng.uniform(0.4, 0.7, n_bld),
        ])
        positions.append(np.column_stack([bld_x, bld_y, bld_z]))
        colours.append(bld_c)
        layers.extend([0] * n_bld)  # background

        # Vehicles (20% of Gaussians — 5 cars)
        n_veh = N - n_road - n_sky - n_bld
        for vi in range(5):
            n_per_veh = n_veh // 5
            lane      = rng.choice([-2.5, -0.5, 1.5, 3.5])
            veh_z     = rng.uniform(3.0, s * 2.0)   # ahead of the default camera
            veh_x     = rng.normal(lane, 0.15, n_per_veh)
            veh_y     = rng.uniform(0.0, 1.5, n_per_veh)
            veh_z_pts = rng.normal(veh_z, 0.8, n_per_veh)
            veh_col   = np.tile(rng.uniform(0.1, 0.9, 3), (n_per_veh, 1))
            veh_col  += rng.normal(0, 0.05, veh_col.shape)
            veh_col   = np.clip(veh_col, 0, 1)
            positions.append(np.column_stack([veh_x, veh_y, veh_z_pts]))
            colours.append(veh_col)
            layers.extend([1] * n_per_veh)  # vehicle

        pos_np  = np.vstack(positions).astype(np.float32)[:N]
        col_np  = np.vstack(colours).astype(np.float32)[:N]
        lay_np  = np.array(layers, dtype=np.int64)[:N]

        # Size and opacity per element. Without training, the Gaussians must be
        # large and opaque enough to form continuous surfaces when rendered.
        n_total = len(pos_np)
        scale_np = np.empty((n_total, 3), dtype=np.float32)
        opac_np = np.empty(n_total, dtype=np.float32)
        road_end = n_road
        sky_end = road_end + n_sky
        bld_end = sky_end + n_bld
        scale_np[:road_end] = [0.9, 0.03, 0.9]      # flat discs on the road
        opac_np[:road_end] = 0.9
        scale_np[road_end:sky_end] = [5.0, 5.0, 5.0]  # broad sky patches
        opac_np[road_end:sky_end] = 0.8
        scale_np[sky_end:bld_end] = [0.6, 0.9, 0.6]   # building facades
        opac_np[sky_end:bld_end] = 0.9
        scale_np[bld_end:] = [0.3, 0.3, 0.45]         # car bodies
        opac_np[bld_end:] = 0.95
        scale_np *= rng.uniform(0.8, 1.2, (n_total, 1)).astype(np.float32)

        with torch.no_grad():
            self.positions.data  = torch.from_numpy(pos_np).to(self.device)
            self.scales.data     = torch.log(torch.from_numpy(scale_np)).to(self.device)
            self.opacities.data  = torch.logit(
                torch.from_numpy(opac_np).unsqueeze(1)
            ).to(self.device)
            # Convert RGB to SH dc coefficient
            self.sh_dc.data      = torch.from_numpy(
                (col_np - 0.5) / 0.28209479
            ).to(self.device)
            self.scene_layer.copy_(torch.from_numpy(lay_np).to(self.device))

        log.info(f"Initialised driving scene: {N} Gaussians | "
                 f"road={n_road} sky={n_sky} buildings={n_bld} vehicles={n_veh}")

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "positions":   self.positions.data,
            "scales":      self.scales.data,
            "rotations":   self.rotations.data,
            "opacities":   self.opacities.data,
            "sh_dc":       self.sh_dc.data,
            "sh_rest":     self.sh_rest.data,
            "scene_layer": self.scene_layer,
            "config":      self.config,
        }, path)
        log.info(f"Saved Gaussian scene: {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "GaussianScene":
        ckpt   = torch.load(path, map_location=device, weights_only=False)
        scene  = cls(ckpt["config"], device=device)
        with torch.no_grad():
            scene.positions.data  = ckpt["positions"]
            scene.scales.data     = ckpt["scales"]
            scene.rotations.data  = ckpt["rotations"]
            scene.opacities.data  = ckpt["opacities"]
            scene.sh_dc.data      = ckpt["sh_dc"]
            scene.sh_rest.data    = ckpt["sh_rest"]
            scene.scene_layer.copy_(ckpt["scene_layer"])
        return scene

    def __repr__(self):
        return (f"GaussianScene(n={self.n_gaussians}, "
                f"sh_degree={self.config.sh_degree}, "
                f"device={self.device})")
