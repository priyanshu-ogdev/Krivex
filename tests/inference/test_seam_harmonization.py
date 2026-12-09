"""Regression tests for unblended lock edges, Poisson LF harmony, and DiT minimal feature editing."""

from __future__ import annotations

import numpy as np
from krivex_inference.backends.polish_backend_qwen import QwenImage21Backend
from krivex_inference.orchestrator.model_registry import REGISTRY, Tier
from krivex_inference.verifiers.lock_preservation import LockPreservationVerifier
from PIL import Image, ImageDraw


def test_crisp_default_lock_has_zero_edge_blending_and_poisson_preserves_hf_edges() -> None:
    backend = QwenImage21Backend(REGISTRY[Tier.POLISH_DEFAULT], strict=False)
    verifier = LockPreservationVerifier()

    # Portrait donor with sharp facial features on a medium-toned backdrop
    donor = Image.new("RGB", (320, 320), (185, 190, 200))
    d = ImageDraw.Draw(donor)
    d.ellipse([60, 40, 260, 280], fill=(224, 178, 146))
    d.ellipse([115, 115, 145, 145], fill=(35, 35, 65))
    d.ellipse([175, 115, 205, 145], fill=(35, 35, 65))

    # Striped high-frequency exterior canvas so we can verify exterior crisp edges remain unblurred
    canvas = Image.new("RGB", (400, 400), (240, 242, 245))
    cd = ImageDraw.Draw(canvas)
    for y in range(0, 400, 6):
        cd.line([(0, y), (400, y)], fill=(226, 228, 232), width=2)

    region = {
        "id": "portrait_crop",
        "bbox": [100, 80, 160, 180],
        "source_asset_id": "user_portrait",
        "source_crop_bbox": [0.0, 0.0, 1.0, 1.0],
    }
    donor_map = {"user_portrait": donor}

    # 1. Default mode ("crisp"): ZERO edge blending or exterior blur; 100% bit-exact inside & crisp outside
    crisp = backend._apply_locked_regions(
        source_img=canvas,
        rendered_img=canvas,
        locked_regions=[region],
        donor_map=donor_map,
    )
    assert verifier.score(canvas, crisp, [region], donor_map=donor_map) == 1.0
    arr_c = np.asarray(crisp)
    arr_canvas = np.asarray(canvas)
    # Adjacent 1px exterior border is NOT smeared/blended into donor color
    assert np.array_equal(arr_c[79, 100:260], arr_canvas[79, 100:260])

    # Sharp unblended inpaint mask (strict binary 0 inside lock, 255 outside)
    crisp_mask = np.asarray(backend._build_inpaint_mask((400, 400), [region]))
    assert np.all(crisp_mask[80:260, 100:260] == 0)
    assert np.all(crisp_mask[79, 100:260] == 255)

    # 2. Opt-in Poisson mode ("poisson"): boosts seam_score while keeping HF texture & 1.0 interior score
    poisson_img = backend._apply_locked_regions(
        source_img=canvas,
        rendered_img=canvas,
        locked_regions=[region],
        donor_map=donor_map,
        edge_preservation_mode="poisson",
        seam_collar_px=4,
    )
    assert verifier.score(canvas, poisson_img, [region], donor_map=donor_map) == 1.0
    assert np.array_equal(np.asarray(poisson_img)[80:260, 100:260], arr_c[80:260, 100:260])
    seam_crisp = verifier.seam_score(crisp, [region])
    seam_poisson = verifier.seam_score(poisson_img, [region])
    assert seam_crisp is not None and seam_poisson is not None
    assert seam_poisson > seam_crisp


def test_minimal_feature_edit_mode_applies_subtle_edits_without_edge_blur() -> None:
    backend = QwenImage21Backend(REGISTRY[Tier.POLISH_DEFAULT], strict=False)

    # Original sharp face crop with crisp eye/brow contrast
    src = Image.new("RGB", (256, 256), (240, 240, 245))
    d_src = ImageDraw.Draw(src)
    d_src.rectangle([64, 64, 192, 192], fill=(220, 175, 145))
    d_src.rectangle([88, 104, 112, 116], fill=(25, 25, 45))
    d_src.rectangle([144, 104, 168, 116], fill=(25, 25, 45))

    # Generated image applies warm rim lighting tint (+28 R, -18 B) inside the minimal-edit face box
    rendered = Image.new("RGB", (256, 256), (240, 240, 245))
    d_ren = ImageDraw.Draw(rendered)
    d_ren.rectangle([64, 64, 192, 192], fill=(248, 180, 120))

    min_edit_region = {
        "id": "face_relight",
        "bbox": [64, 64, 128, 128],
        "preserve_mode": "minimal_edit",
        "feature_edit_strength": 0.40,
    }

    edited = backend._apply_locked_regions(src, rendered, [min_edit_region])
    arr_src = np.asarray(src, dtype=np.float32)
    arr_ed = np.asarray(edited, dtype=np.float32)

    # Low-frequency warm lighting shift took effect inside [64:192, 64:192]
    assert float(arr_ed[72:96, 72:96, 0].mean()) > float(arr_src[72:96, 72:96, 0].mean()) + 5.0
    # Crisp eye detail contrast (high frequency) was preserved from source rather than wiped flat by rendered
    eye_contrast_ed = float(arr_ed[75, 75].mean() - arr_ed[110, 100].mean())
    assert eye_contrast_ed > 60.0
    # Outside box stays completely unblended
    assert np.array_equal(arr_ed[63, 64:192], arr_src[63, 64:192])

    # Inpaint mask carries proportional edit weight (not hard 0) for minimal_edit and stays 255 outside
    mask = np.asarray(backend._build_inpaint_mask((256, 256), [min_edit_region]))
    assert 50 <= int(mask[128, 128]) <= 150
    assert int(mask[10, 10]) == 255
