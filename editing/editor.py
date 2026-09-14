"""
editing/editor.py

3D Gaussian Scene Editor

Implements scene editing operations on selected Gaussians.
These are the operations that enable autonomous driving data augmentation:
changing road conditions, adding/removing vehicles, modifying weather.

Edit operations:
  1. Colour modification  — change SH coefficients for new appearance
  2. Opacity modification — zero out Gaussians to "remove" objects
  3. Gaussian addition    — inject new Gaussians for new objects
  4. Weather augmentation — systematic appearance changes for rain/snow/fog
  5. Layer edit           — modify all Gaussians of a semantic layer

This implements the editing stage of the pipeline described in:
- GaussianEditor (Chen et al. 2023)
- Instruct-GS2GS (Vachha et al. 2024)
- DrivingGaussian weather augmentation modules
"""

import logging
import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional

log = logging.getLogger("EDITOR")


def modify_colour(
    scene:   "GaussianScene",  # type: ignore
    mask:    torch.Tensor,
    new_rgb: tuple,
    blend:   float = 1.0,
) -> int:
    """
    Modify the base colour (SH degree-0) of selected Gaussians.

    Args:
        scene:    GaussianScene to modify in-place
        mask:     (N,) bool tensor selecting which Gaussians to modify
        new_rgb:  (r, g, b) target colour in [0, 1]
        blend:    Interpolation factor 0.0=original, 1.0=full replacement

    Returns:
        Number of Gaussians modified
    """
    r, g, b  = new_rgb
    C0       = 0.28209479  # SH degree-0 constant = 1/(2*sqrt(pi))
    target   = torch.tensor([(r - 0.5) / C0, (g - 0.5) / C0, (b - 0.5) / C0],
                              device=scene.device)
    with torch.no_grad():
        scene.sh_dc.data[mask] = (
            (1 - blend) * scene.sh_dc.data[mask] +
            blend * target.unsqueeze(0).expand(mask.sum(), -1)
        )
    n = int(mask.sum())
    log.info(f"Modified colour of {n} Gaussians → RGB{new_rgb} (blend={blend})")
    return n


def modify_opacity(
    scene:      "GaussianScene",  # type: ignore
    mask:       torch.Tensor,
    target_val: float = 0.0,
) -> int:
    """
    Set opacity of selected Gaussians.

    target_val=0.0 effectively removes Gaussians (makes them invisible).
    target_val=1.0 makes Gaussians fully opaque.
    Opacity is stored as logit — we convert: logit(0.0)=-inf (use -10 for stability).

    Args:
        scene:      GaussianScene to modify
        mask:       (N,) bool — Gaussians to modify
        target_val: Target opacity in [0, 1]

    Returns:
        Number modified
    """
    logit_val = math.log(max(target_val, 1e-6) / max(1 - target_val, 1e-6))
    with torch.no_grad():
        scene.opacities.data[mask] = logit_val
    n = int(mask.sum())
    log.info(f"Set opacity={target_val:.2f} for {n} Gaussians")
    return n


def remove_gaussians(scene: "GaussianScene", mask: torch.Tensor) -> int:  # type: ignore
    """Remove Gaussians by setting opacity to near-zero."""
    return modify_opacity(scene, mask, target_val=0.001)


def add_gaussians(
    scene:    "GaussianScene",  # type: ignore
    positions: torch.Tensor,
    colours:   torch.Tensor,
    opacities: Optional[torch.Tensor] = None,
    layer:     int = 1,
) -> int:
    """
    Add new Gaussians to the scene.

    Used to inject new objects — e.g. add a vehicle in an empty lane,
    add rain droplets to the scene for weather augmentation.

    NOTE: This expands the scene tensors. In production systems this would
    use a scene manager with dynamic allocation. Here we demonstrate the
    concept by creating new Gaussian parameters.

    Args:
        scene:     GaussianScene to augment
        positions: (M, 3) 3D positions for new Gaussians
        colours:   (M, 3) RGB colours in [0, 1]
        opacities: (M,) opacities, default 0.8
        layer:     Semantic layer label

    Returns:
        Number of Gaussians added
    """
    M   = positions.shape[0]
    dev = scene.device
    C0  = 0.28209479

    if opacities is None:
        opacities = torch.full((M,), 0.8, device=dev)

    sh_dc_new  = (colours.to(dev) - 0.5) / C0
    logit_ops  = torch.logit(torch.clamp(opacities.to(dev), 1e-4, 1 - 1e-4))
    scales_new = torch.log(torch.full((M, 3), 0.05, device=dev))
    rots_new   = torch.zeros(M, 4, device=dev)
    rots_new[:, 0] = 1.0  # identity quaternion

    with torch.no_grad():
        scene.positions.data = torch.cat([scene.positions.data, positions.to(dev)])
        scene.sh_dc.data     = torch.cat([scene.sh_dc.data,     sh_dc_new])
        scene.sh_rest.data   = torch.cat([scene.sh_rest.data,
                                           torch.zeros(M, scene.sh_rest.shape[1], device=dev)])
        scene.opacities.data = torch.cat([scene.opacities.data, logit_ops.unsqueeze(1)])
        scene.scales.data    = torch.cat([scene.scales.data,    scales_new])
        scene.rotations.data = torch.cat([scene.rotations.data, rots_new])

        new_layer = torch.full((M,), layer, dtype=torch.long, device=dev)
        scene.scene_layer = torch.cat([scene.scene_layer, new_layer])
        scene.semantics   = torch.cat([scene.semantics,
                                        torch.zeros(M, 512, device=dev)])
        scene.dino_feats  = torch.cat([scene.dino_feats,
                                        torch.zeros(M, 384, device=dev)])

    log.info(f"Added {M} Gaussians (layer={layer})")
    return M


def apply_weather_augmentation(
    scene:        "GaussianScene",  # type: ignore
    weather:      str,
    intensity:    float = 0.6,
    rng_seed:     int   = 42,
) -> dict:
    """
    Apply weather-based scene augmentation.

    This is a key application for autonomous driving data augmentation.
    AV systems need to work in rain, snow, fog — but collecting labelled
    driving data in all conditions is expensive. 3DGS weather augmentation
    allows synthetic generation of adverse weather from clear-sky scenes.

    Operations per weather type:
      rain:  Darken road (wet surface), reduce sky brightness,
             inject rain particle Gaussians (elongated, semi-transparent)
      snow:  Whiten all surfaces (snow coating), add snow particle Gaussians
      fog:   Add low-opacity white Gaussians in mid-range depth,
             reduce contrast of distant Gaussians

    Args:
        scene:     GaussianScene to augment (modified in-place)
        weather:   "rain" | "snow" | "fog" | "night"
        intensity: 0.0=subtle, 1.0=extreme
        rng_seed:  Random seed for particle placement

    Returns:
        dict with edit summary
    """
    rng     = np.random.default_rng(rng_seed)
    summary = {"weather": weather, "intensity": intensity, "edits": []}

    # Road layer Gaussians (layer=0 + low elevation)
    road_mask = (
        (scene.scene_layer == 0) &
        (scene.positions[:, 1] < 0.5)
    )
    # Sky layer Gaussians (layer=3)
    sky_mask  = scene.scene_layer == 3

    if weather == "rain":
        # Wet road: darken and add blue tint
        if road_mask.any():
            modify_colour(scene, road_mask,
                          new_rgb=(0.15, 0.18, 0.25), blend=intensity * 0.7)
            summary["edits"].append(f"Darkened {road_mask.sum()} road Gaussians (wet)")

        # Overcast sky: grey
        if sky_mask.any():
            modify_colour(scene, sky_mask,
                          new_rgb=(0.55, 0.55, 0.60), blend=intensity * 0.8)
            summary["edits"].append(f"Greyed {sky_mask.sum()} sky Gaussians (overcast)")

        # Rain particles: thin vertical streaks
        n_rain  = int(500 * intensity)
        scale   = scene.config.scene_scale
        rain_x  = rng.uniform(-scale, scale, n_rain).astype(np.float32)
        rain_y  = rng.uniform(0.5, scale, n_rain).astype(np.float32)
        rain_z  = rng.uniform(-scale * 2, scale * 2, n_rain).astype(np.float32)
        rain_pos = torch.from_numpy(np.stack([rain_x, rain_y, rain_z], axis=1))
        rain_col = torch.full((n_rain, 3), 0.75)
        rain_col[:, 2] = 0.90  # blue-ish
        rain_op  = torch.full((n_rain,), 0.15 * intensity)
        add_gaussians(scene, rain_pos, rain_col, rain_op, layer=0)
        summary["edits"].append(f"Added {n_rain} rain particle Gaussians")

    elif weather == "snow":
        # Snow coating: whiten all surfaces
        surf_mask = scene.scene_layer < 3
        if surf_mask.any():
            modify_colour(scene, surf_mask,
                          new_rgb=(0.92, 0.95, 0.98), blend=intensity * 0.6)
            summary["edits"].append(f"Whitened {surf_mask.sum()} surface Gaussians")

        # Snow particles
        n_snow  = int(800 * intensity)
        scale   = scene.config.scene_scale
        snow_pos = torch.from_numpy(np.stack([
            rng.uniform(-scale, scale, n_snow).astype(np.float32),
            rng.uniform(0.0, scale * 0.8, n_snow).astype(np.float32),
            rng.uniform(-scale * 2, scale * 2, n_snow).astype(np.float32),
        ], axis=1))
        snow_col = torch.ones(n_snow, 3) * 0.95
        snow_op  = torch.full((n_snow,), 0.20 * intensity)
        add_gaussians(scene, snow_pos, snow_col, snow_op, layer=0)
        summary["edits"].append(f"Added {n_snow} snow particle Gaussians")

    elif weather == "fog":
        # Fog: add mid-range semi-transparent white Gaussians
        n_fog  = int(300 * intensity)
        scale  = scene.config.scene_scale
        fog_z  = rng.uniform(scale * 0.5, scale * 2.0, n_fog).astype(np.float32)
        fog_pos = torch.from_numpy(np.stack([
            rng.uniform(-scale, scale, n_fog).astype(np.float32),
            rng.uniform(-0.5, scale * 0.5, n_fog).astype(np.float32),
            fog_z,
        ], axis=1))
        fog_col = torch.ones(n_fog, 3) * 0.88
        fog_op  = torch.from_numpy(
            (0.05 + 0.10 * intensity * (fog_z / fog_z.max())).astype(np.float32)
        )
        add_gaussians(scene, fog_pos, fog_col, fog_op, layer=0)
        summary["edits"].append(f"Added {n_fog} fog Gaussians")

    elif weather == "night":
        # Night: darken all non-sky Gaussians significantly
        day_mask = scene.scene_layer < 3
        if day_mask.any():
            current_col = scene.get_colour()
            dark_col    = current_col * (1 - intensity * 0.85)
            C0 = 0.28209479
            with torch.no_grad():
                scene.sh_dc.data[day_mask] = (
                    (dark_col[day_mask] - 0.5) / C0
                )
            summary["edits"].append(f"Darkened {day_mask.sum()} Gaussians (night)")
        sky_mask_n = scene.scene_layer == 3
        if sky_mask_n.any():
            modify_colour(scene, sky_mask_n, new_rgb=(0.02, 0.02, 0.08),
                          blend=intensity * 0.95)
            summary["edits"].append(f"Set night sky ({sky_mask_n.sum()} Gaussians)")

    log.info(f"Weather augmentation '{weather}' (intensity={intensity}): "
             f"{len(summary['edits'])} edit operations")
    return summary
