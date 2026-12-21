"""
evaluation/metrics.py

Novel View Synthesis Evaluation Metrics

Standard metrics used in 3DGS papers and autonomous driving benchmarks
to evaluate scene reconstruction and editing quality.

Metrics implemented:
  PSNR  — Peak Signal-to-Noise Ratio (higher = better, dB)
  SSIM  — Structural Similarity Index (higher = better, [0,1])
  LPIPS — Learned Perceptual Image Patch Similarity (lower = better)
  CLIP Score — Semantic alignment between edit and text prompt (higher = better)

These are the metrics used in:
  - Kerbl et al. 2023 (original 3DGS paper): PSNR, SSIM, LPIPS
  - LangSplat, GaussianEditor: CLIP score for edit quality

Fallbacks: if the `lpips` package or CLIP is not installed, LPIPS is replaced
by a scaled MSE and the CLIP score by random embeddings. evaluate_edit()
reports which backend produced each number (`lpips_backend`,
`clip_backend`), so fallback values are never mistaken for the real metric.
Install requirements-full.txt to use the real models.

Autonomous driving benchmarks (nuScenes, Waymo, KITTI) use PSNR and SSIM
to evaluate novel view synthesis quality for data augmentation.
"""

import math
import logging
import torch
import torch.nn.functional as F

log = logging.getLogger("EVAL")


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Peak Signal-to-Noise Ratio.

    PSNR = 20 * log10(MAX) - 10 * log10(MSE)

    For normalised images (MAX=1.0):
    PSNR = -10 * log10(MSE)

    Typical values in 3DGS:
      < 25 dB:  poor
      25-30 dB: acceptable
      30-35 dB: good (state of the art in complex outdoor scenes)
      > 35 dB:  excellent

    Args:
        pred, target: (H, W, 3) float tensors in [0, 1]

    Returns:
        PSNR in decibels
    """
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return float("inf")
    return float(-10 * math.log10(mse.item() + 1e-10))


def compute_ssim(pred: torch.Tensor, target: torch.Tensor,
                 window_size: int = 11) -> float:
    """
    Structural Similarity Index Measure.

    Measures: luminance, contrast, and structural similarity.
    More correlated with human visual perception than PSNR.

    Args:
        pred, target: (H, W, 3) float tensors in [0, 1]

    Returns:
        SSIM in [0, 1] (1.0 = identical)
    """
    pred_b   = pred.permute(2, 0, 1).unsqueeze(0)    # (1, 3, H, W)
    target_b = target.permute(2, 0, 1).unsqueeze(0)

    C1, C2   = 0.01**2, 0.03**2
    channel  = pred_b.shape[1]

    gauss1d  = torch.Tensor([
        math.exp(-(x - window_size // 2)**2 / (2 * 1.5**2))
        for x in range(window_size)
    ])
    gauss1d /= gauss1d.sum()
    kernel   = torch.outer(gauss1d, gauss1d)
    kernel   = kernel.expand(channel, 1, window_size, window_size).to(pred.device)
    pad      = window_size // 2

    mu1    = F.conv2d(pred_b,   kernel, padding=pad, groups=channel)
    mu2    = F.conv2d(target_b, kernel, padding=pad, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2

    s1  = F.conv2d(pred_b*pred_b,     kernel, padding=pad, groups=channel) - mu1_sq
    s2  = F.conv2d(target_b*target_b, kernel, padding=pad, groups=channel) - mu2_sq
    s12 = F.conv2d(pred_b*target_b,   kernel, padding=pad, groups=channel) - mu1_mu2

    ssim_map = ((2*mu1_mu2+C1) * (2*s12+C2)) / ((mu1_sq+mu2_sq+C1) * (s1+s2+C2))
    return float(ssim_map.mean().item())


def lpips_backend() -> str:
    """Return which implementation compute_lpips() uses."""
    try:
        import lpips  # noqa: F401
        return "lpips-vgg"
    except ImportError:
        return "mse-fallback"


def compute_lpips(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Learned Perceptual Image Patch Similarity.

    Uses deep VGG features to measure perceptual similarity.
    Lower = more perceptually similar.

    Falls back to a scaled MSE if the lpips package is not installed. That
    fallback is NOT LPIPS; use lpips_backend() to see which one ran.

    Args:
        pred, target: (H, W, 3) float tensors in [0, 1]

    Returns:
        LPIPS in [0, 1] (0.0 = identical)
    """
    try:
        import lpips
        loss_fn = lpips.LPIPS(net="vgg", verbose=False)
        loss_fn.eval()

        pred_b   = pred.permute(2, 0, 1).unsqueeze(0) * 2 - 1    # [-1,1]
        target_b = target.permute(2, 0, 1).unsqueeze(0) * 2 - 1

        with torch.no_grad():
            score = loss_fn(pred_b, target_b)
        return float(score.item())

    except ImportError:
        # Fallback when lpips is not installed: scaled MSE. This is a pixel
        # difference, not a perceptual metric, and is labelled as such.
        mse = F.mse_loss(pred, target)
        return float(torch.clamp(mse * 5, 0, 1).item())


def compute_clip_score(
    image:       torch.Tensor,
    text_prompt: str,
    device:      str = "cpu",
) -> float:
    """
    CLIP similarity between rendered image and text edit prompt.

    Used to verify semantic edit quality — did "make the road wet" actually
    produce a rendering that looks like a wet road to CLIP?

    Args:
        image:       (H, W, 3) rendered image
        text_prompt: Text description of the intended edit
        device:      torch device

    Returns:
        Cosine similarity in [-1, 1] (higher = better semantic match)
    """
    from semantic.embedder import compute_clip_similarity
    return compute_clip_similarity(image, text_prompt, device=device)


def evaluate_edit(
    rendered_original: torch.Tensor,
    rendered_edited:   torch.Tensor,
    edit_prompt:       str,
    reference:         torch.Tensor = None,
    device:            str = "cpu",
) -> dict:
    """
    Full evaluation suite for a scene edit.

    Compares original vs edited render and optionally vs ground truth.

    Args:
        rendered_original: (H, W, 3) original scene render
        rendered_edited:   (H, W, 3) after editing
        edit_prompt:       Text description of the edit (for CLIP score)
        reference:         (H, W, 3) optional ground truth for reconstruction
        device:            torch device

    Returns:
        dict with all metric values
    """
    results = {}

    # Edit-original comparison (how much the scene changed)
    results["edit_psnr"]  = round(compute_psnr(rendered_edited, rendered_original), 3)
    results["edit_ssim"]  = round(compute_ssim(rendered_edited, rendered_original), 4)
    results["edit_lpips"] = round(compute_lpips(rendered_edited, rendered_original), 4)

    # Reference quality (if ground truth available)
    if reference is not None:
        results["recon_psnr"]  = round(compute_psnr(rendered_edited, reference), 3)
        results["recon_ssim"]  = round(compute_ssim(rendered_edited, reference), 4)
        results["recon_lpips"] = round(compute_lpips(rendered_edited, reference), 4)

    # Semantic alignment (CLIP score)
    results["clip_score"] = compute_clip_score(rendered_edited, edit_prompt, device)

    # Which implementation produced each number
    from semantic.embedder import clip_backend
    results["lpips_backend"] = lpips_backend()
    results["clip_backend"]  = clip_backend(device)

    # Note: edit_psnr compares the edited render with the ORIGINAL render, so
    # it measures how much the edit changed the image, not image quality. A
    # strong edit such as rain should give a low edit_psnr. The CLIP score is
    # the measure of whether the edit matches the prompt.

    log.info(
        f"Edit evaluation | PSNR={results['edit_psnr']:.1f} dB | "
        f"SSIM={results['edit_ssim']:.4f} | LPIPS={results['edit_lpips']:.4f} | "
        f"CLIP={results['clip_score']:.3f} "
        f"(lpips: {results['lpips_backend']}, clip: {results['clip_backend']})"
    )
    return results
