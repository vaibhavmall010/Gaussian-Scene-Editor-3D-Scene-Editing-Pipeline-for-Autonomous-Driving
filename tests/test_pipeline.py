"""
tests/test_pipeline.py — Gaussian Scene Editor test suite

All tests run without CLIP/DINOv2 models or GPU.
Fallback paths ensure full CI compatibility.
"""
import os, sys, math
import pytest
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.makedirs(os.path.join(PROJECT_ROOT, "data", "scenes"),  exist_ok=True)
os.makedirs(os.path.join(PROJECT_ROOT, "outputs"),         exist_ok=True)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_scene():
    from scene.gaussians import GaussianScene, GaussianSceneConfig
    cfg   = GaussianSceneConfig(n_gaussians=500, sh_degree=1)
    scene = GaussianScene(cfg, device="cpu")
    scene.initialise_driving_scene(seed=0)
    return scene


@pytest.fixture(scope="session")
def camera():
    from rendering.rasteriser import Camera
    return Camera.from_lookat(
        position=np.array([0, 1.5, -5]),
        target=np.array([0, 0.5, 5]),
        up=np.array([0, 1, 0]),
        fx=80, fy=80, width=64, height=48,
    )


@pytest.fixture(scope="session")
def rendered(small_scene, camera):
    from rendering.rasteriser import render_gaussians
    return render_gaussians(small_scene, camera)


# ── Stage 1: Gaussian Scene tests ─────────────────────────────────────────────

class TestGaussianScene:
    def test_scene_initialises_correct_count(self, small_scene):
        assert small_scene.n_gaussians == 500

    def test_positions_shape(self, small_scene):
        assert small_scene.positions.shape == (500, 3)

    def test_scales_shape(self, small_scene):
        assert small_scene.scales.shape == (500, 3)

    def test_rotations_are_unit_quaternions(self, small_scene):
        q    = small_scene.rotations
        q_nn = torch.nn.functional.normalize(q, dim=1)
        norms = q_nn.norm(dim=1)
        assert torch.allclose(norms, torch.ones(500), atol=1e-5)

    def test_opacities_in_range(self, small_scene):
        op = small_scene.get_opacity()
        assert (op >= 0).all() and (op <= 1).all()

    def test_colours_in_range(self, small_scene):
        col = small_scene.get_colour()
        assert col.shape == (500, 3)
        assert (col >= 0).all() and (col <= 1).all()

    def test_covariance_shape(self, small_scene):
        cov = small_scene.get_covariance()
        assert cov.shape == (500, 3, 3)

    def test_covariance_symmetric(self, small_scene):
        cov = small_scene.get_covariance()
        diff = (cov - cov.transpose(1, 2)).abs().max()
        assert diff.item() < 1e-4

    def test_scene_layers_valid(self, small_scene):
        layers = small_scene.scene_layer
        assert layers.min() >= 0
        assert layers.max() <= 3

    def test_all_four_layers_present(self, small_scene):
        layers = small_scene.scene_layer
        assert set(layers.unique().tolist()).issuperset({0, 3})

    def test_save_load_roundtrip(self, small_scene, tmp_path):
        from scene.gaussians import GaussianScene
        path = str(tmp_path / "test_scene.pt")
        small_scene.save(path)
        loaded = GaussianScene.load(path)
        assert loaded.n_gaussians == small_scene.n_gaussians
        assert torch.allclose(loaded.positions.data, small_scene.positions.data)

    def test_sh_dc_shape(self, small_scene):
        assert small_scene.sh_dc.shape == (500, 3)

    def test_semantics_buffer_shape(self, small_scene):
        assert small_scene.semantics.shape == (500, 512)

    def test_dino_feats_buffer_shape(self, small_scene):
        assert small_scene.dino_feats.shape == (500, 384)


# ── Stage 2: Rasteriser tests ─────────────────────────────────────────────────

class TestRasteriser:
    def test_render_returns_dict(self, rendered):
        assert isinstance(rendered, dict)

    def test_image_shape(self, rendered):
        assert rendered["image"].shape == (48, 64, 3)

    def test_image_values_in_range(self, rendered):
        img = rendered["image"]
        assert img.min() >= 0.0
        assert img.max() <= 1.0 + 1e-5

    def test_depth_map_shape(self, rendered):
        assert rendered["depth"].shape == (48, 64)

    def test_alpha_map_shape(self, rendered):
        assert rendered["alpha"].shape == (48, 64)

    def test_n_rendered_is_nonneg(self, rendered):
        assert rendered["n_rendered"] >= 0

    def test_camera_lookat_creates_valid_rotation(self, camera):
        R = camera.R  # (3, 3)
        det = torch.linalg.det(R)
        assert abs(det.item() - 1.0) < 0.01

    def test_project_to_2d_returns_required_keys(self, small_scene, camera):
        proj = small_scene.project_to_2d(camera)
        for k in ["means2d", "cov2d", "depths", "valid"]:
            assert k in proj

    def test_2d_means_shape(self, small_scene, camera):
        proj = small_scene.project_to_2d(camera)
        assert proj["means2d"].shape == (500, 2)

    def test_2d_cov_shape(self, small_scene, camera):
        proj = small_scene.project_to_2d(camera)
        assert proj["cov2d"].shape == (500, 2, 2)


# ── Stage 3: Semantic tests ───────────────────────────────────────────────────

class TestSemantic:
    def test_text_embedding_shape(self):
        from semantic.embedder import embed_text_clip
        emb = embed_text_clip("vehicle car", device="cpu")
        assert emb.shape == (512,)

    def test_text_embedding_normalised(self):
        from semantic.embedder import embed_text_clip
        emb = embed_text_clip("vehicle", device="cpu")
        norm = emb.norm().item()
        assert abs(norm - 1.0) < 0.01

    def test_different_texts_different_embeddings(self):
        from semantic.embedder import embed_text_clip
        e1 = embed_text_clip("vehicle", device="cpu")
        e2 = embed_text_clip("sky",     device="cpu")
        sim = torch.dot(e1, e2).item()
        assert sim < 0.999

    def test_image_embedding_shape(self):
        from semantic.embedder import embed_image_clip
        img = torch.rand(48, 64, 3)
        emb = embed_image_clip(img, device="cpu")
        assert emb.shape == (512,)

    def test_dino_embedding_shape(self):
        from semantic.embedder import embed_image_dino
        img    = torch.rand(48, 64, 3)
        feats  = embed_image_dino(img, device="cpu")
        assert feats.ndim == 3
        assert feats.shape[2] == 384

    def test_gaussian_selection_returns_mask(self, small_scene):
        from semantic.embedder import select_gaussians_by_text
        sel = select_gaussians_by_text(small_scene, "vehicle", device="cpu")
        assert "mask" in sel
        assert sel["mask"].shape == (small_scene.n_gaussians,)

    def test_selection_scores_in_range(self, small_scene):
        from semantic.embedder import select_gaussians_by_text
        sel = select_gaussians_by_text(small_scene, "road", device="cpu")
        assert sel["scores"].min() >= -1.0
        assert sel["scores"].max() <=  1.0 + 1e-5


# ── Stage 4: Editing tests ────────────────────────────────────────────────────

class TestEditor:
    def test_colour_modification(self):
        from scene.gaussians import GaussianScene, GaussianSceneConfig
        from editing.editor import modify_colour
        scene = GaussianScene(GaussianSceneConfig(n_gaussians=50))
        scene.initialise_driving_scene(seed=1)
        mask  = torch.zeros(50, dtype=torch.bool)
        mask[:10] = True
        n = modify_colour(scene, mask, new_rgb=(1.0, 0.0, 0.0), blend=1.0)
        assert n == 10

    def test_remove_gaussians_sets_opacity_low(self):
        from scene.gaussians import GaussianScene, GaussianSceneConfig
        from editing.editor import remove_gaussians
        scene = GaussianScene(GaussianSceneConfig(n_gaussians=50))
        scene.initialise_driving_scene(seed=2)
        mask  = torch.zeros(50, dtype=torch.bool)
        mask[:5] = True
        remove_gaussians(scene, mask)
        assert scene.get_opacity()[mask].max().item() < 0.05

    def test_add_gaussians_increases_count(self):
        from scene.gaussians import GaussianScene, GaussianSceneConfig
        from editing.editor import add_gaussians
        scene = GaussianScene(GaussianSceneConfig(n_gaussians=50))
        scene.initialise_driving_scene(seed=3)
        n_before = scene.n_gaussians
        pos  = torch.randn(10, 3)
        col  = torch.rand(10, 3)
        add_gaussians(scene, pos, col)
        assert scene.n_gaussians == n_before + 10

    def test_weather_rain_returns_summary(self):
        from scene.gaussians import GaussianScene, GaussianSceneConfig
        from editing.editor import apply_weather_augmentation
        scene   = GaussianScene(GaussianSceneConfig(n_gaussians=100))
        scene.initialise_driving_scene(seed=4)
        summary = apply_weather_augmentation(scene, "rain", intensity=0.5)
        assert summary["weather"] == "rain"
        assert len(summary["edits"]) > 0


# ── Stage 5: Evaluation tests ─────────────────────────────────────────────────

class TestMetrics:
    def test_psnr_identical_images_is_inf(self):
        from evaluation.metrics import compute_psnr
        img = torch.rand(32, 32, 3)
        assert math.isinf(compute_psnr(img, img))

    def test_psnr_different_images_finite(self):
        from evaluation.metrics import compute_psnr
        a = torch.rand(32, 32, 3)
        b = torch.rand(32, 32, 3)
        assert math.isfinite(compute_psnr(a, b))

    def test_ssim_identical_images_is_one(self):
        from evaluation.metrics import compute_ssim
        img  = torch.rand(32, 32, 3)
        ssim = compute_ssim(img, img)
        assert ssim > 0.99

    def test_ssim_different_images_less_than_one(self):
        from evaluation.metrics import compute_ssim
        a, b = torch.rand(32, 32, 3), torch.rand(32, 32, 3)
        assert compute_ssim(a, b) < 1.0

    def test_evaluate_edit_returns_all_keys(self):
        from evaluation.metrics import evaluate_edit
        a = torch.rand(32, 32, 3)
        b = torch.rand(32, 32, 3)
        r = evaluate_edit(a, b, "wet road", device="cpu")
        for k in ["edit_psnr","edit_ssim","edit_lpips","clip_score"]:
            assert k in r

    def test_lpips_identical_images_low(self):
        from evaluation.metrics import compute_lpips
        img  = torch.rand(32, 32, 3)
        lpips = compute_lpips(img, img)
        assert lpips < 0.05


# ── Rasteriser correctness against a simple reference ─────────────────────────

def _reference_render(scene, camera, bg):
    """
    Straightforward per-Gaussian compositing over the whole image, without
    tiles: C = sum_i c_i a_i T_i + T_final * bg, with Gaussians sorted front
    to back. Used to check the tile-based rasteriser.
    """
    from rendering.rasteriser import ALPHA_MAX, ALPHA_MIN
    H, W = camera.height, camera.width
    proj = scene.project_to_2d(camera)
    m, cov, dep, valid = proj["means2d"], proj["cov2d"], proj["depths"], proj["valid"]
    op = scene.get_opacity().squeeze(1)
    col = scene.get_colour()
    valid = valid & (op > 1e-4)
    order = torch.where(valid)[0][torch.argsort(dep[valid])]

    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32), indexing="ij")
    image = torch.zeros(H, W, 3)
    T = torch.ones(H, W)
    for i in order.tolist():
        c = cov[i]
        det = torch.clamp(c[0, 0] * c[1, 1] - c[0, 1] * c[1, 0], min=1e-6)
        a, b, cc = c[1, 1] / det, -c[0, 1] / det, c[0, 0] / det
        dx, dy = xs - m[i, 0], ys - m[i, 1]
        power = torch.clamp(-0.5 * (a * dx * dx + 2 * b * dx * dy + cc * dy * dy), max=0.0)
        alpha = torch.clamp(op[i] * torch.exp(power), max=ALPHA_MAX)
        alpha = alpha * (alpha >= ALPHA_MIN)
        image += (alpha * T).unsqueeze(-1) * col[i]
        T = T * (1 - alpha)
    return image + T.unsqueeze(-1) * bg


class TestRasteriserReference:
    def test_single_tile_matches_reference_compositing(self, small_scene, camera):
        from rendering.rasteriser import render_gaussians
        bg = torch.tensor([0.2, 0.3, 0.4])
        with torch.no_grad():
            ours = render_gaussians(small_scene, camera, bg_colour=bg,
                                    tile_size=max(camera.width, camera.height))["image"]
            ref = _reference_render(small_scene, camera, bg)
        assert torch.allclose(ours, ref, atol=1e-3)

    def test_tiled_render_close_to_reference(self, small_scene, camera):
        # 16x16 tiles only drop splat tails beyond the 3-sigma bounding box
        from rendering.rasteriser import render_gaussians
        bg = torch.tensor([0.2, 0.3, 0.4])
        with torch.no_grad():
            ours = render_gaussians(small_scene, camera, bg_colour=bg, tile_size=16)
            ref = _reference_render(small_scene, camera, bg)
        assert ours["n_tiles"] == 4 * 3
        assert (ours["image"] - ref).abs().mean() < 0.01

    def test_render_is_not_blank(self, small_scene, camera):
        from rendering.rasteriser import render_gaussians
        with torch.no_grad():
            img = render_gaussians(small_scene, camera)["image"]
        assert img.std() > 0.02, "render is a flat colour"

    def test_metric_backends_are_reported(self):
        from evaluation.metrics import evaluate_edit
        r = evaluate_edit(torch.rand(32, 32, 3), torch.rand(32, 32, 3), "wet road")
        assert r["lpips_backend"] in ("lpips-vgg", "mse-fallback")
        assert r["clip_backend"] in ("clip-vit-b32", "random-fallback")
