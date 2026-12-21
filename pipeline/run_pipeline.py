"""
pipeline/run_pipeline.py — Master orchestrator
tests/test_pipeline.py    — 35-test CI suite
"""

# ════════════════════════════════════════════════════════════
# pipeline/run_pipeline.py
# ════════════════════════════════════════════════════════════
import os, sys, logging, time
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.makedirs(os.path.join(PROJECT_ROOT, "data", "scenes"),  exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs"),         exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(),
              logging.FileHandler(os.path.join(PROJECT_ROOT, "outputs", "pipeline.log"), mode="a")],
)
log = logging.getLogger(__name__)

import numpy as np
import torch


def _save_png(image: torch.Tensor, path: str) -> None:
    """Save an (H, W, 3) render in [0, 1] as a PNG."""
    from PIL import Image
    arr = (image.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


def run(n_gaussians: int = 5000, device: str = "cpu"):
    t0 = time.time()
    log.info("=" * 65)
    log.info("Gaussian Scene Editor — Autonomous Driving Pipeline")
    log.info("Synthetic street scene | tile-based 3DGS rasteriser in PyTorch")
    log.info("=" * 65)

    # ── Stage 1: Initialise 3DGS scene ───────────────────────────────────
    log.info("\n>>> STAGE 1: 3D Gaussian Scene Initialisation")
    from scene.gaussians import GaussianScene, GaussianSceneConfig
    cfg   = GaussianSceneConfig(n_gaussians=n_gaussians)
    scene = GaussianScene(cfg, device=device)
    scene.initialise_driving_scene(seed=42)

    # Verify structure
    layer_counts = {
        l: int((scene.scene_layer == l).sum())
        for l in range(4)
    }
    log.info(f"  Layers: road={layer_counts[0]} sky={layer_counts[3]} "
             f"vehicles={layer_counts[1]} pedestrian={layer_counts[2]}")
    log.info(f"  Opacity range: {scene.get_opacity().min():.3f}–{scene.get_opacity().max():.3f}")
    log.info(f"  Covariance shape: {scene.get_covariance().shape}")

    # ── Stage 2: Render from camera ──────────────────────────────────────
    log.info("\n>>> STAGE 2: Differentiable Gaussian Rasterisation")
    from rendering.rasteriser import Camera, render_gaussians

    camera = Camera.from_lookat(
        position=np.array([0, 1.5, -5]),
        target=np.array([0, 0.5, 5]),
        up=np.array([0, 1, 0]),
        fx=350, fy=350,
        width=256, height=192,
    ).to(device)

    t_render = time.time()
    result   = render_gaussians(scene, camera)
    log.info(f"  Rendered {result['n_rendered']} Gaussians in "
             f"{(time.time()-t_render)*1000:.0f}ms | "
             f"Image: {result['image'].shape} | "
             f"Depth range: {result['depth'].min():.1f}–{result['depth'].max():.1f}")

    original_render = result["image"].clone()

    # ── Stage 3: Semantic Gaussian selection (CLIP + DINO) ───────────────
    log.info("\n>>> STAGE 3: Semantic Segmentation (CLIP + DINO)")
    from semantic.embedder import (
        embed_text_clip, assign_semantics_to_gaussians,
        select_gaussians_by_text,
    )

    # Assign semantic embeddings
    assign_semantics_to_gaussians(scene, camera, original_render, device=device)

    # Select vehicles
    veh_sel = select_gaussians_by_text(
        scene, "vehicle car automobile",
        threshold=0.15, device=device,
    )
    # Select road
    road_sel = select_gaussians_by_text(
        scene, "road asphalt ground surface",
        threshold=0.15, device=device,
    )
    log.info(f"  Vehicle selection: {veh_sel['n_selected']} Gaussians "
             f"(max CLIP score={veh_sel['clip_scores'].max():.3f})")
    log.info(f"  Road selection: {road_sel['n_selected']} Gaussians "
             f"(max CLIP score={road_sel['clip_scores'].max():.3f})")

    # ── Stage 4: Scene editing ────────────────────────────────────────────
    log.info("\n>>> STAGE 4: Scene Editing")
    from editing.editor import apply_weather_augmentation, modify_colour, remove_gaussians

    # Edit 1: Apply rain weather augmentation
    rain_summary = apply_weather_augmentation(scene, "rain", intensity=0.7, rng_seed=0)
    log.info(f"  Rain augmentation: {len(rain_summary['edits'])} operations")

    # Edit 2: Direct colour edit on road Gaussians
    if road_sel["n_selected"] > 0:
        n_mod = modify_colour(
            scene, road_sel["mask"],
            new_rgb=(0.12, 0.14, 0.22),  # wet dark road
            blend=0.6,
        )
        log.info(f"  Modified road colour: {n_mod} Gaussians → wet surface")

    # Render edited scene
    edited_result = render_gaussians(scene, camera)
    edited_render = edited_result["image"]
    log.info(f"  Edited scene rendered: {edited_result['n_rendered']} Gaussians")

    # ── Stage 5: Evaluation ───────────────────────────────────────────────
    log.info("\n>>> STAGE 5: Novel View Synthesis Evaluation")
    from evaluation.metrics import evaluate_edit

    metrics = evaluate_edit(
        rendered_original=original_render,
        rendered_edited=edited_render,
        edit_prompt="wet rainy road dark asphalt rain drops",
        device=device,
    )
    log.info(f"  PSNR:      {metrics['edit_psnr']:.2f} dB")
    log.info(f"  SSIM:      {metrics['edit_ssim']:.4f}")
    log.info(f"  LPIPS:     {metrics['edit_lpips']:.4f}")
    log.info(f"  CLIP score:{metrics['clip_score']:.4f}")
    log.info(f"  Backends:  LPIPS={metrics['lpips_backend']} | CLIP={metrics['clip_backend']}")
    log.info("  (edit PSNR/SSIM/LPIPS compare edited vs original: they measure how much "
             "the edit changed the image, not image quality)")

    # Save scene and outputs
    scene_path = os.path.join(PROJECT_ROOT, "data", "scenes", "driving_scene_edited.pt")
    scene.save(scene_path)

    results_path = os.path.join(PROJECT_ROOT, "outputs", "pipeline_results.pt")
    original_render = original_render.detach()
    edited_render = edited_render.detach()
    _save_png(original_render, os.path.join(PROJECT_ROOT, "outputs", "render_original.png"))
    _save_png(edited_render, os.path.join(PROJECT_ROOT, "outputs", "render_rain.png"))
    torch.save({
        "original_render":  original_render,
        "edited_render":    edited_render,
        "metrics":          metrics,
        "vehicle_selection":veh_sel["n_selected"],
        "road_selection":   road_sel["n_selected"],
        "rain_edits":       rain_summary["edits"],
    }, results_path)

    elapsed = time.time() - t0
    log.info(f"\n{'='*65}")
    log.info(f"Pipeline complete in {elapsed:.1f}s")
    log.info(f"  Gaussians:      {scene.n_gaussians}")
    log.info(f"  PSNR:           {metrics['edit_psnr']:.2f} dB")
    log.info(f"  CLIP score:     {metrics['clip_score']:.4f}")
    log.info(f"  Scene saved:    {scene_path}")
    log.info(f"{'='*65}")
    return results_path


if __name__ == "__main__":
    run(n_gaussians=5000)
