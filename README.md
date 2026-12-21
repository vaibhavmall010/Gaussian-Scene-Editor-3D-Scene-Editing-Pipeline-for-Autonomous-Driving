# Gaussian Scene Editor: 3D Scene Editing Pipeline for Autonomous Driving

A compact, CPU-friendly PyTorch implementation of a 3D Gaussian Splatting
(3DGS) editing pipeline for driving scenes: build a scene out of 3D Gaussians,
render it with a tile-based rasteriser, select Gaussians with a text prompt and
apply edits such as rain, then evaluate the edit.

![Original vs. rain edit](docs/renders.png)

## Pipeline

1. **Scene** (`scene/gaussians.py`): a synthetic street scene (road, sky,
   buildings, vehicles) stored as 3DGS parameters: position, log-scale,
   rotation quaternion, opacity logit and spherical-harmonic colour.
   Projection to 2D follows EWA splatting (cov2d = J W Σ Wᵀ Jᵀ, plus a 0.3
   pixel dilation), as in Kerbl et al. (2023).
2. **Rendering** (`rendering/rasteriser.py`): tile-based rasterisation in
   pure PyTorch. Gaussians are culled with their 3-sigma radius, sorted front
   to back, assigned to 16 x 16 pixel tiles, and alpha-composited per tile
   (C = Σ cᵢ αᵢ Tᵢ + T_final · background, α clamped to 0.99, splats below
   1/255 skipped, early stop once transmittance drops below 1e-4).
3. **Semantic selection** (`semantic/embedder.py`): text-conditioned
   selection of Gaussians by combining CLIP (text-image) and DINOv2 (visual)
   features with the scene's layer labels.
4. **Editing** (`editing/editor.py`): colour, opacity, add/remove and weather
   edits on the selected Gaussians.
5. **Evaluation** (`evaluation/metrics.py`): PSNR, SSIM, LPIPS and CLIP score.

## Honest notes on scope

- This is not a CUDA rasteriser and there is no training on real captures;
  the scene is generated, not reconstructed from images. The goal is a
  readable, testable implementation of the 3DGS rendering and editing steps.
- CLIP, DINOv2 and LPIPS are optional. If they are not installed, the code
  falls back to random embeddings and to a scaled MSE, logs a warning, and
  reports the backend in the metrics (`clip_backend`, `lpips_backend`).
  Install `requirements-full.txt` for the real models.
- The edit PSNR/SSIM/LPIPS compare the edited render with the original. They
  measure how much an edit changed the image, not reconstruction quality.

## Quickstart

```bash
pip install -r requirements.txt          # core (CPU)
pip install -r requirements-full.txt     # optional: CLIP, LPIPS
pytest tests/ -q
python pipeline/run_pipeline.py          # writes outputs/render_original.png and render_rain.png
```

The test suite includes a check of the tile-based renderer against a plain
per-Gaussian reference compositor. CI (GitHub Actions) runs the tests and a
pipeline smoke test on every push.

## References

- Kerbl, Kopanas, Leimkühler, Drettakis. *3D Gaussian Splatting for Real-Time
  Radiance Field Rendering.* SIGGRAPH 2023. arXiv:2308.04079
- Zwicker, Pfister, van Baar, Gross. *EWA Splatting.* IEEE TVCG 2002.
- Chen et al. *GaussianEditor.* CVPR 2024.
