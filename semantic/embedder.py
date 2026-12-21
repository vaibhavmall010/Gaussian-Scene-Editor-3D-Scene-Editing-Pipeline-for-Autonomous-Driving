"""
semantic/embedder.py

Semantic Gaussian Segmentation using CLIP + DINOv2

This module implements text-guided semantic selection of 3D Gaussians
using two complementary vision-language models:

CLIP (Contrastive Language-Image Pre-Training):
  - Radford et al. 2021, OpenAI
  - Joint embedding space for text and images
  - ViT-B/32: 512-dimensional embeddings
  - Text prompt → 512-dim vector
  - Image patch → 512-dim vector
  - Cosine similarity selects semantically matching regions
  - Use case: "select all vehicles", "select the wet road"

DINOv2 (Self-supervised Vision Transformer):
  - Oquab et al. 2023, Meta AI
  - Dense patch-level features with spatial precision
  - ViT-S/14: 384-dimensional patch embeddings at 14×14 pixel granularity
  - No text conditioning — purely spatial, no vision-language alignment
  - Use case: precise spatial boundaries, fine object masks

Combined approach (CLIP + DINO):
  CLIP provides semantic alignment (text ↔ image)
  DINO provides spatial precision (patch-level boundaries)
  Combined score = w_clip * clip_score + w_dino * dino_score
  Default: w_clip=0.7, w_dino=0.3

This mirrors the approach in:
- Feature 3DGS (Zhou et al. 2024) — distills CLIP/DINO features into Gaussian parameters
- SAGA (Cen et al. 2023) — Segment Any Gaussian using SAM + DINO
- LangSplat (Qin et al. 2024) — language-embedded 3D Gaussians

Autonomous driving data augmentation systems use similar text-conditioned
Gaussian selection
to modify specific semantic regions (e.g., "change road to wet",
"remove parked vehicles", "add snow to rooftops").
"""

import logging
import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional

log = logging.getLogger("SEMANTIC")

CLIP_DIM  = 512   # CLIP ViT-B/32 embedding dimension
DINO_DIM  = 384   # DINOv2 ViT-S/14 embedding dimension


# ── Model loaders ─────────────────────────────────────────────────────────────

_clip_model    = None
_clip_preproc  = None
_dino_model    = None
_clip_failed   = False   # remember failed loads so we warn once, not per call
_dino_failed   = False


def load_clip(device: str = "cpu"):
    """Load CLIP ViT-B/32. Returns (model, preprocess) tuple."""
    global _clip_model, _clip_preproc, _clip_failed
    if _clip_model is not None:
        return _clip_model, _clip_preproc
    if _clip_failed:
        return None, None

    try:
        import clip  # pip install -r requirements-full.txt
        log.info("Loading CLIP ViT-B/32...")
        _clip_model, _clip_preproc = clip.load("ViT-B/32", device=device)
        _clip_model.eval()
        log.info("CLIP loaded")
        return _clip_model, _clip_preproc
    except Exception as e:
        log.warning(f"CLIP unavailable: {e}. Falling back to RANDOM embeddings: "
                    "text selection and CLIP scores are not meaningful. "
                    "Install requirements-full.txt for the real model.")
        _clip_model = None
        _clip_failed = True
        return None, None


def load_dino(device: str = "cpu"):
    """Load DINOv2 ViT-S/14."""
    global _dino_model, _dino_failed
    if _dino_model is not None:
        return _dino_model
    if _dino_failed:
        return None

    try:
        log.info("Loading DINOv2 ViT-S/14...")
        _dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14",
                                      verbose=False)
        _dino_model = _dino_model.to(device).eval()
        log.info("DINOv2 loaded")
        return _dino_model
    except Exception as e:
        log.warning(f"DINOv2 unavailable: {e}. Falling back to RANDOM features: "
                    "the DINOv2 part of the selection score is not meaningful.")
        _dino_failed = True
        return None


def clip_backend(device: str = "cpu") -> str:
    """Return "clip-vit-b32" if CLIP loaded, otherwise "random-fallback"."""
    model, _ = load_clip(device)
    return "clip-vit-b32" if model is not None else "random-fallback"


def dino_backend(device: str = "cpu") -> str:
    """Return "dinov2-vits14" if DINOv2 loaded, otherwise "random-fallback"."""
    return "dinov2-vits14" if load_dino(device) is not None else "random-fallback"


# ── Embedding extraction ──────────────────────────────────────────────────────

def embed_text_clip(text: str, device: str = "cpu") -> torch.Tensor:
    """
    Encode text using CLIP.

    Args:
        text:   Natural language description, e.g. "wet road", "parked car"
        device: torch device

    Returns:
        (512,) normalised text embedding
    """
    model, _ = load_clip(device)
    if model is None:
        # Deterministic fallback for testing
        rng = np.random.default_rng(hash(text) % (2**31))
        vec = rng.standard_normal(CLIP_DIM).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        return torch.from_numpy(vec).to(device)

    try:
        import clip
        with torch.no_grad():
            tokens = clip.tokenize([text]).to(device)
            feat   = model.encode_text(tokens).float()
            feat   = F.normalize(feat, dim=-1)
        return feat.squeeze(0)
    except Exception as e:
        log.warning(f"Text embedding failed: {e}")
        rng = np.random.default_rng(hash(text) % (2**31))
        vec = rng.standard_normal(CLIP_DIM).astype(np.float32)
        return torch.from_numpy(vec / np.linalg.norm(vec)).to(device)


def embed_image_clip(
    image: torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Encode image using CLIP image encoder.

    Args:
        image: (H, W, 3) float32 tensor in [0, 1]
        device: torch device

    Returns:
        (512,) normalised global image embedding
    """
    model, preprocess = load_clip(device)
    if model is None:
        rng = np.random.default_rng(0)
        vec = rng.standard_normal(CLIP_DIM).astype(np.float32)
        return torch.from_numpy(vec / np.linalg.norm(vec)).to(device)

    from PIL import Image
    img_np  = (image.cpu().numpy() * 255).astype(np.uint8)
    pil_img = Image.fromarray(img_np)
    inp     = preprocess(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = model.encode_image(inp).float()
        feat = F.normalize(feat, dim=-1)
    return feat.squeeze(0)


def embed_image_patches_clip(
    image:      torch.Tensor,
    patch_size: int = 32,
    device:     str = "cpu",
) -> torch.Tensor:
    """
    Extract CLIP embeddings for overlapping image patches.
    Used to assign CLIP features to individual Gaussians based on
    which image region they project to.

    Args:
        image:      (H, W, 3) rendered image
        patch_size: Size of each patch in pixels (CLIP ViT-B/32 uses 32)
        device:     torch device

    Returns:
        (n_patches_h, n_patches_w, 512) per-patch CLIP embeddings
    """
    model, preprocess = load_clip(device)
    H, W  = image.shape[:2]
    n_h   = H // patch_size
    n_w   = W // patch_size

    if model is None or n_h == 0 or n_w == 0:
        rng   = np.random.default_rng(0)
        feats = rng.standard_normal((max(n_h,1), max(n_w,1), CLIP_DIM)).astype(np.float32)
        norms = np.linalg.norm(feats, axis=-1, keepdims=True)
        return torch.from_numpy(feats / np.maximum(norms, 1e-8)).to(device)

    from PIL import Image
    patch_feats = []
    img_np = (image.detach().cpu().numpy() * 255).astype(np.uint8)

    for i in range(n_h):
        row_feats = []
        for j in range(n_w):
            patch   = img_np[i*patch_size:(i+1)*patch_size,
                              j*patch_size:(j+1)*patch_size]
            pil_p   = Image.fromarray(patch).resize((224, 224))
            inp     = preprocess(pil_p).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = model.encode_image(inp).float()
                feat = F.normalize(feat, dim=-1)
            row_feats.append(feat.squeeze(0))
        patch_feats.append(torch.stack(row_feats))

    return torch.stack(patch_feats)  # (n_h, n_w, 512)


def embed_image_dino(
    image:  torch.Tensor,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Extract DINOv2 dense patch features from an image.

    DINOv2 ViT-S/14 processes images as 14×14 pixel patches.
    For a 224×224 input → 16×16 = 256 patch tokens, each 384-dim.
    These dense features provide spatial precision that CLIP lacks.

    Args:
        image: (H, W, 3) float32 tensor in [0, 1]
        device: torch device

    Returns:
        (n_patches_h, n_patches_w, 384) per-patch DINOv2 features
    """
    model = load_dino(device)

    target_size = 224
    patch_size  = 14
    n_patches   = target_size // patch_size  # = 16

    if model is None:
        rng   = np.random.default_rng(1)
        feats = rng.standard_normal((n_patches, n_patches, DINO_DIM)).astype(np.float32)
        norms = np.linalg.norm(feats, axis=-1, keepdims=True)
        return torch.from_numpy(feats / np.maximum(norms, 1e-8)).to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    img_t = image.permute(2, 0, 1).unsqueeze(0).to(device)  # (1, 3, H, W)
    img_t = F.interpolate(img_t, size=(target_size, target_size), mode="bilinear",
                          align_corners=False)
    img_t = (img_t - mean) / std

    with torch.no_grad():
        out = model.forward_features(img_t)
        # Patch tokens: exclude [CLS] token
        patch_tokens = out["x_norm_patchtokens"]  # (1, n_patches², 384)
        patch_tokens = patch_tokens.squeeze(0)     # (n_patches², 384)
        patch_grid   = patch_tokens.view(n_patches, n_patches, DINO_DIM)

    return patch_grid  # (16, 16, 384)


# ── Gaussian semantic assignment ──────────────────────────────────────────────

def assign_semantics_to_gaussians(
    scene:    "GaussianScene",  # type: ignore
    camera:   "Camera",         # type: ignore
    image:    torch.Tensor,
    device:   str = "cpu",
) -> None:
    """
    Assign CLIP and DINO features to each Gaussian based on its
    projected image location.

    For each valid Gaussian:
    1. Find its 2D projection location (x, y) in the rendered image
    2. Sample the CLIP patch embedding at that location
    3. Sample the DINO patch embedding at that location
    4. Store in scene.semantics and scene.dino_feats

    This "feature lifting" from 2D to 3D is the approach used in
    Feature 3DGS and LangSplat.
    """
    H, W = camera.height, camera.width
    proj = scene.project_to_2d(camera)

    means2d = proj["means2d"]   # (N, 2)
    valid   = proj["valid"]     # (N,)

    clip_patches = embed_image_patches_clip(image, patch_size=32, device=device)
    dino_patches = embed_image_dino(image, device=device)

    n_h_c, n_w_c = clip_patches.shape[:2]  # CLIP grid
    n_h_d, n_w_d = dino_patches.shape[:2]  # DINO grid

    with torch.no_grad():
        for i in torch.where(valid)[0]:
            x = means2d[i, 0].item()
            y = means2d[i, 1].item()

            # CLIP feature — sample from patch grid
            ci = int(y / H * n_h_c)
            cj = int(x / W * n_w_c)
            ci = max(0, min(ci, n_h_c - 1))
            cj = max(0, min(cj, n_w_c - 1))
            scene.semantics[i] = clip_patches[ci, cj]

            # DINO feature — finer spatial resolution
            di = int(y / H * n_h_d)
            dj = int(x / W * n_w_d)
            di = max(0, min(di, n_h_d - 1))
            dj = max(0, min(dj, n_w_d - 1))
            scene.dino_feats[i] = dino_patches[di, dj]


# ── Text-guided Gaussian selection ────────────────────────────────────────────

def select_gaussians_by_text(
    scene:       "GaussianScene",  # type: ignore
    text_prompt: str,
    threshold:   float = 0.20,
    w_clip:      float = 0.70,
    w_dino:      float = 0.30,
    device:      str   = "cpu",
    top_k:       Optional[int] = None,
) -> dict:
    """
    Select Gaussians matching a text description using CLIP similarity.

    Algorithm:
    1. Encode text_prompt with CLIP → (512,) text embedding
    2. Compute cosine similarity between text embedding and each
       Gaussian's CLIP feature (assigned in assign_semantics_to_gaussians)
    3. Optionally combine with DINO spatial features
    4. Select Gaussians above threshold (or top_k)

    Args:
        scene:        GaussianScene with semantic embeddings assigned
        text_prompt:  Natural language, e.g. "vehicle", "road surface"
        threshold:    Minimum CLIP cosine similarity (default 0.20)
        w_clip:       Weight for CLIP score
        w_dino:       Weight for DINO score (not directly comparable —
                      used as spatial refinement via Gaussian mean shift)
        top_k:        If set, return top-k matching Gaussians

    Returns:
        dict with: mask (N,) bool, scores (N,) float, n_selected int,
                   selected_indices tensor
    """
    text_emb = embed_text_clip(text_prompt, device=device)  # (512,)

    # CLIP similarity
    clip_feats  = scene.semantics.to(device)      # (N, 512)
    clip_norms  = F.normalize(clip_feats, dim=-1)
    text_norm   = F.normalize(text_emb.unsqueeze(0), dim=-1)
    clip_scores = (clip_norms @ text_norm.T).squeeze(1)  # (N,)

    # DINO spatial refinement score (within-cluster coherence)
    dino_feats  = scene.dino_feats.to(device)     # (N, 384)
    dino_norms  = F.normalize(dino_feats, dim=-1)
    dino_mean   = F.normalize(dino_norms[clip_scores > threshold].mean(0, keepdim=True) + 1e-8, dim=-1)
    if dino_mean.isnan().any():
        dino_scores = torch.zeros_like(clip_scores)
    else:
        dino_scores = (dino_norms @ dino_mean.T).squeeze(1)

    # Combined score
    combined = w_clip * clip_scores + w_dino * dino_scores

    if top_k is not None:
        _, top_idx  = torch.topk(combined, k=min(top_k, len(combined)))
        mask        = torch.zeros(len(combined), dtype=torch.bool, device=device)
        mask[top_idx] = True
    else:
        mask = combined > threshold

    selected = torch.where(mask)[0]
    log.info(f"Selected {len(selected)} Gaussians for '{text_prompt}' "
             f"(threshold={threshold}, max_score={combined.max():.3f})")

    return {
        "mask":             mask,
        "scores":           combined,
        "clip_scores":      clip_scores,
        "n_selected":       int(mask.sum()),
        "selected_indices": selected,
    }


def compute_clip_similarity(
    image:       torch.Tensor,
    text_prompt: str,
    device:      str = "cpu",
) -> float:
    """
    Compute CLIP similarity between a rendered image and a text prompt.
    Used as a metric to evaluate semantic edit quality.

    Higher score = rendered image more closely matches the text description.
    Used in evaluation stage to verify "rainy road" edit produced a rainy road.
    """
    img_emb  = embed_image_clip(image, device=device)
    text_emb = embed_text_clip(text_prompt, device=device)
    score    = float(F.cosine_similarity(
        img_emb.unsqueeze(0), text_emb.unsqueeze(0)
    ).item())
    return round(score, 4)
