"""SOTA optimization, conditioning, flow-shift, loss, and EMA helpers for Qwen-Image-2.1 DoRA."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .qwen_buckets import compute_cover_crop_transform

log = logging.getLogger("krivex_training.polish.dora_sota")


def compute_dynamic_flow_shift_mu(
    image_seq_len: int,
    *,
    base_seq_len: int = 256,
    max_seq_len: int = 8192,
    base_shift: float = 0.5,
    max_shift: float = 0.9,
) -> float:
    """Match Diffusers' FlowMatchEulerDiscreteScheduler linear mu interpolation."""
    if max_seq_len <= base_seq_len:
        return float(base_shift)
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return float(image_seq_len) * m + b


def apply_exponential_flow_shift(
    u: torch.Tensor,
    mu: float,
    *,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Apply Diffusers' exponential rectified-flow time shift to continuous u in (0, 1).

    Matches ``time_shift_type == 'exponential'`` used by Qwen/Qwen-Image-2.1:
      sigma(u) = exp(mu) / (exp(mu) + (1 / u - 1))
    """
    u_clamped = u.float().clamp(min=eps, max=1.0 - eps)
    exp_mu = math.exp(mu)
    return exp_mu / (exp_mu + (1.0 / u_clamped - 1.0))


def sample_shifted_logit_normal(
    batch_size: int,
    *,
    image_seq_len: int,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    use_dynamic_shifting: bool = True,
    base_seq_len: int = 256,
    max_seq_len: int = 8192,
    base_shift: float = 0.5,
    max_shift: float = 0.9,
    minimal_edit_prob: float = 0.0,
    minimal_edit_range: tuple[float, float] = (0.05, 0.40),
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample normalized flow timesteps aligned with Qwen-Image-2.1 inference shifting.

    When ``minimal_edit_prob > 0``, mixes partial-horizon timesteps in ``minimal_edit_range``
    so the DiT allocates explicit capacity to subtle, non-blended feature & face edits.
    """
    z = torch.randn((batch_size,), device=device, dtype=torch.float32, generator=generator)
    u = torch.sigmoid(z * logit_std + logit_mean).clamp(1e-4, 1.0 - 1e-4)
    if use_dynamic_shifting:
        mu = compute_dynamic_flow_shift_mu(
            image_seq_len,
            base_seq_len=base_seq_len,
            max_seq_len=max_seq_len,
            base_shift=base_shift,
            max_shift=max_shift,
        )
        u = apply_exponential_flow_shift(u, mu)

    if minimal_edit_prob > 0.0:
        lo, hi = float(minimal_edit_range[0]), float(minimal_edit_range[1])
        mix = torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator) < float(
            minimal_edit_prob
        )
        sub = lo + (hi - lo) * torch.rand((batch_size,), device=device, dtype=torch.float32, generator=generator)
        u = torch.where(mix, sub.clamp(1e-4, 1.0 - 1e-4), u)
    return u


def apply_post_encoding_text_dropout(
    prompt_embeds: torch.Tensor,
    prompt_embeds_mask: torch.Tensor | None,
    user_text_spans: list[tuple[int, int]],
    *,
    dropout_prob: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero/mask only user prompt tokens after `<|vision_end|>`, preserving condition image slots.

    This enables classifier-free guidance (CFG) caption dropout without changing the
    `<image1>` token positions or breaking `image_pad_mask` equality across a batch.
    """
    bsz, seq_len, _ = prompt_embeds.shape
    if prompt_embeds_mask is None:
        mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=prompt_embeds.device)
    else:
        mask = prompt_embeds_mask.bool().clone()

    if dropout_prob <= 0.0:
        return prompt_embeds, mask

    embeds = prompt_embeds.clone()
    probs = torch.rand((bsz,), device=prompt_embeds.device, generator=generator)
    for idx in range(bsz):
        if float(probs[idx]) < dropout_prob:
            start, end = user_text_spans[idx]
            start_c = max(0, min(seq_len, int(start)))
            end_c = max(start_c, min(seq_len, int(end)))
            if end_c > start_c:
                embeds[idx, start_c:end_c].zero_()
                mask[idx, start_c:end_c] = False
    return embeds, mask


def _sobel_xy_gradients(latent_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute depthwise Sobel spatial X and Y finite differences over `[B, C, H, W]` latents."""
    c = latent_bchw.shape[1]
    dtype = torch.float32
    device = latent_bchw.device
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=dtype,
        device=device,
    ).view(1, 1, 3, 3).expand(c, 1, 3, 3) / 8.0
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        dtype=dtype,
        device=device,
    ).view(1, 1, 3, 3).expand(c, 1, 3, 3) / 8.0
    x = latent_bchw.float()
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return gx, gy


def _normalize_spatial_mask_4d(
    spatial_mask: torch.Tensor | None,
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor | None:
    if spatial_mask is None:
        return None
    m = spatial_mask.squeeze(2) if spatial_mask.ndim == 5 else spatial_mask
    if m.ndim == 3:
        m = m.unsqueeze(1)
    m = m.to(device=device, dtype=torch.float32)
    if m.shape[0] != batch_size:
        m = m[:batch_size]
    if m.shape[-2] != height or m.shape[-1] != width:
        m = F.interpolate(m, size=(height, width), mode="nearest")
    return m.clamp(0.0, 1.0)


def compute_masked_flow_matching_loss(
    model_pred: torch.Tensor,
    target: torch.Tensor,
    weighting: torch.Tensor,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample normalized flow-matching MSE excluding masked PII-blurred regions."""
    diff_sq = weighting.float() * (model_pred.float() - target.float()) ** 2
    if spatial_mask is None:
        return torch.mean(diff_sq.reshape(diff_sq.shape[0], -1), dim=1).mean()

    pred_4d = diff_sq.squeeze(2) if diff_sq.ndim == 5 else diff_sq
    m = _normalize_spatial_mask_4d(
        spatial_mask,
        pred_4d.shape[0],
        pred_4d.shape[2],
        pred_4d.shape[3],
        pred_4d.device,
    )
    assert m is not None
    masked = pred_4d * m
    # Scale by valid spatial fraction so partially-masked images keep gradient magnitude invariant.
    valid_spatial = m.sum(dim=(1, 2, 3)).clamp(min=1.0) * float(pred_4d.shape[1])
    per_sample = masked.sum(dim=(1, 2, 3)) / valid_spatial
    return per_sample.mean()


def latent_sobel_edge_loss(
    model_pred: torch.Tensor,
    clean_latent: torch.Tensor,
    noisy_latent: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    sigma_cutoff: float = 0.55,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """High-frequency UI structural/typography gradient loss on one-step clean latent estimate.

    In rectified flow ``x_t = (1 - sigma) * x + sigma * eps`` with target ``v = eps - x``,
    the exact analytical clean latent recovery is ``x_hat = x_t - sigma * v_pred``.
    Gated smoothly by ``(1 - sigma)^2`` below ``sigma_cutoff`` so high-noise steps never destabilize.
    """
    pred_4d = model_pred.squeeze(2) if model_pred.ndim == 5 else model_pred
    clean_4d = clean_latent.squeeze(2) if clean_latent.ndim == 5 else clean_latent
    noisy_4d = noisy_latent.squeeze(2) if noisy_latent.ndim == 5 else noisy_latent

    sig_flat = sigmas.reshape(sigmas.shape[0], 1, 1, 1).float()
    gate = ((1.0 - sig_flat).clamp(min=0.0) ** 2) * (sig_flat < sigma_cutoff).float()
    if float(gate.sum()) == 0.0:
        return model_pred.new_zeros((), dtype=torch.float32)

    clean_hat = noisy_4d.float() - sig_flat * pred_4d.float()
    pred_gx, pred_gy = _sobel_xy_gradients(clean_hat)
    tgt_gx, tgt_gy = _sobel_xy_gradients(clean_4d.float())
    diff = (F.l1_loss(pred_gx, tgt_gx, reduction="none") + F.l1_loss(pred_gy, tgt_gy, reduction="none")) * 0.5
    m = _normalize_spatial_mask_4d(
        spatial_mask,
        diff.shape[0],
        diff.shape[2],
        diff.shape[3],
        diff.device,
    )
    if m is None:
        per_sample = diff.mean(dim=(1, 2, 3), keepdim=True) * gate
        return per_sample.mean()
    # Shrink mask by 1px border so Sobel 3x3 kernels do not straddle blurred PII edges.
    safe_m = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
    valid_spatial = safe_m.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0) * float(diff.shape[1])
    per_sample = ((diff * safe_m).sum(dim=(1, 2, 3), keepdim=True) / valid_spatial) * gate
    return per_sample.mean()


def _haar_dwt_2x2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Orthonormal 2x2 2D Haar DWT returning `(LL, [LH|HL|HH])` subbands aligned to 2x2 patches."""
    if x.shape[-2] % 2 != 0:
        x = F.pad(x, (0, 0, 0, 1), mode="reflect")
    if x.shape[-1] % 2 != 0:
        x = F.pad(x, (0, 1, 0, 0), mode="reflect")
    c = x.shape[1]
    base_kernels = torch.tensor(
        [
            [[0.5, 0.5], [0.5, 0.5]],    # LL (low-pass)
            [[0.5, 0.5], [-0.5, -0.5]],  # LH (horizontal edge / baseline)
            [[0.5, -0.5], [0.5, -0.5]],  # HL (vertical divider / glyph stem)
            [[0.5, -0.5], [-0.5, 0.5]],  # HH (diagonal stroke / rounded corner)
        ],
        dtype=x.dtype,
        device=x.device,
    )
    weight = base_kernels.unsqueeze(1).repeat(c, 1, 1, 1)  # [4*C, 1, 2, 2]
    bands = F.conv2d(x, weight, stride=2, groups=c).view(x.shape[0], c, 4, x.shape[-2] // 2, x.shape[-1] // 2)
    ll = bands[:, :, 0]
    high_freq = bands[:, :, 1:].reshape(x.shape[0], 3 * c, x.shape[-2] // 2, x.shape[-1] // 2)
    return ll, high_freq


def latent_haar_frequency_loss(
    model_pred: torch.Tensor,
    clean_latent: torch.Tensor,
    noisy_latent: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    sigma_cutoff: float = 0.65,
    levels: int = 2,
    charbonnier_eps: float = 1e-3,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-scale 2x2 Haar wavelet Charbonnier detail loss matching Qwen 2x2 spatial packing.

    Addresses MSE spectral bias without destabilizing high-noise flow trajectories, preserving
    crisp 1px UI borders, small text glyphs, eyes/facial detail, and seam boundaries.
    """
    pred_4d = model_pred.squeeze(2) if model_pred.ndim == 5 else model_pred
    clean_4d = clean_latent.squeeze(2) if clean_latent.ndim == 5 else clean_latent
    noisy_4d = noisy_latent.squeeze(2) if noisy_latent.ndim == 5 else noisy_latent

    sig_flat = sigmas.reshape(sigmas.shape[0], 1, 1, 1).float()
    gate = ((1.0 - sig_flat).clamp(min=0.0) ** 2) * (sig_flat < sigma_cutoff).float()
    if float(gate.sum()) == 0.0:
        return model_pred.new_zeros((), dtype=torch.float32)

    cur_pred = noisy_4d.float() - sig_flat * pred_4d.float()
    cur_clean = clean_4d.float()
    cur_mask = _normalize_spatial_mask_4d(
        spatial_mask, cur_pred.shape[0], cur_pred.shape[2], cur_pred.shape[3], cur_pred.device
    )

    total = model_pred.new_zeros((), dtype=torch.float32)
    level_weight = 1.0
    eps_sq = float(charbonnier_eps) ** 2
    used_levels = 0
    for _ in range(max(1, levels)):
        if min(cur_pred.shape[-2], cur_pred.shape[-1]) < 2:
            break
        cur_pred, hf_pred = _haar_dwt_2x2(cur_pred)
        cur_clean, hf_clean = _haar_dwt_2x2(cur_clean)
        charb = torch.sqrt((hf_pred - hf_clean) ** 2 + eps_sq) - charbonnier_eps
        if cur_mask is not None:
            if cur_mask.shape[-2] % 2 != 0:
                cur_mask = F.pad(cur_mask, (0, 0, 0, 1), mode="replicate")
            if cur_mask.shape[-1] % 2 != 0:
                cur_mask = F.pad(cur_mask, (0, 1, 0, 0), mode="replicate")
            # Exclude any 2x2 cell overlapping blurred PII region from wavelet detail loss.
            cur_mask = 1.0 - F.max_pool2d(1.0 - cur_mask, kernel_size=2, stride=2)
            valid = cur_mask.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1.0) * float(charb.shape[1])
            lvl_loss = ((charb * cur_mask).sum(dim=(1, 2, 3), keepdim=True) / valid) * gate
        else:
            lvl_loss = charb.mean(dim=(1, 2, 3), keepdim=True) * gate
        total = total + level_weight * lvl_loss.mean()
        level_weight *= 0.5
        used_levels += 1

    return total / max(1, used_levels)


def latent_focal_frequency_loss(
    model_pred: torch.Tensor,
    clean_latent: torch.Tensor,
    noisy_latent: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    alpha: float = 1.0,
    sigma_cutoff: float = 0.65,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal Frequency Loss (Jiang et al., IEEE/CVF ICCV 2021) over one-step clean latent estimate.

    Computes 2D rFFT spectrum difference weighted dynamically by
    ``w(u, v) = norm(|F_r(u, v) - F_f(u, v)|^alpha)`` so difficult high-frequency
    facial micro-textures, iris edges, hairline contours, and small UI glyph strokes receive
    focused spectral supervision without blurring boundaries.
    """
    pred_4d = model_pred.squeeze(2) if model_pred.ndim == 5 else model_pred
    clean_4d = clean_latent.squeeze(2) if clean_latent.ndim == 5 else clean_latent
    noisy_4d = noisy_latent.squeeze(2) if noisy_latent.ndim == 5 else noisy_latent

    sig_flat = sigmas.reshape(sigmas.shape[0], 1, 1, 1).float()
    gate = ((1.0 - sig_flat).clamp(min=0.0) ** 2) * (sig_flat < sigma_cutoff).float()
    if float(gate.sum()) == 0.0:
        return model_pred.new_zeros((), dtype=torch.float32)

    clean_hat = noisy_4d.float() - sig_flat * pred_4d.float()
    clean_ref = clean_4d.float()
    m = _normalize_spatial_mask_4d(
        spatial_mask, clean_hat.shape[0], clean_hat.shape[2], clean_hat.shape[3], clean_hat.device
    )
    if m is not None:
        # Exclude PII-blurred ovals prior to global FFT so zero gradient or ringing leaks from masked boxes
        clean_hat = clean_hat * m + clean_ref * (1.0 - m)

    freq_pred = torch.fft.rfft2(clean_hat, norm="ortho")
    freq_tgt = torch.fft.rfft2(clean_ref, norm="ortho")
    diff = freq_pred - freq_tgt
    sq_dist = diff.real.pow(2) + diff.imag.pow(2)
    amp = torch.sqrt(sq_dist + 1e-12)
    weight = amp.detach().pow(float(alpha))
    max_w = weight.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    weight = (weight / max_w).clamp(0.0, 1.0)
    per_sample = (weight * sq_dist).mean(dim=(1, 2, 3), keepdim=True) * gate
    return per_sample.mean()


_FACE_BOX_RE = re.compile(r"face_detected_at_(\d+)_(\d+)(?:_(\d+)_(\d+))?")
_TEXT_PII_BOX_RE = re.compile(r"(?:text_)?pii_detected_at_(\d+)_(\d+)_(\d+)_(\d+)")


def parse_pii_detection_boxes(
    detections: list[Any] | None,
    img_size_wh: tuple[int, int],
    *,
    target_image: Any | None = None,
) -> list[tuple[int, int, int, int]]:
    """Parse 4-coord face/text PII markers or legacy 2-coord face markers into `[x1, y1, x2, y2]` boxes."""
    if not detections:
        return []
    w_img, h_img = max(1, int(img_size_wh[0])), max(1, int(img_size_wh[1]))
    boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        if isinstance(det, (list, tuple)) and len(det) >= 4:
            x1, y1, x2, y2 = (int(det[0]), int(det[1]), int(det[2]), int(det[3]))
            pad_x = pad_y = max(12, int(max(x2 - x1, y2 - y1) * 0.25))
        elif isinstance(det, dict) and all(k in det for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = (int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"]))
            pad_x = pad_y = max(12, int(max(x2 - x1, y2 - y1) * 0.25))
        else:
            det_str = str(det)
            text_match = _TEXT_PII_BOX_RE.search(det_str)
            if text_match:
                x1, y1 = int(text_match.group(1)), int(text_match.group(2))
                x2, y2 = int(text_match.group(3)), int(text_match.group(4))
                # Surface fills already include vertical OCR-drift margin; add a compact 6px pixel guard
                # (expands further at 16x latent scale via dilate_cells without 0.25*width bloat).
                pad_x = 4
                pad_y = 6
            else:
                match = _FACE_BOX_RE.search(det_str)
                if not match:
                    continue
                x1, y1 = int(match.group(1)), int(match.group(2))
                if match.group(3) is not None and match.group(4) is not None:
                    x2, y2 = int(match.group(3)), int(match.group(4))
                else:
                    # Legacy 2-coord marker (`face_detected_at_x1_y1`): measure blurred ROI extent if image given,
                    # otherwise cover a conservative avatar/portrait footprint anchored at (x1, y1).
                    est = max(48, min(w_img, h_img) // 6)
                    if target_image is not None:
                        est = estimate_blur_extent_around_point(target_image, x1, y1, default_size=est)
                    x2, y2 = x1 + est, y1 + est
                pad_x = pad_y = max(12, int(max(x2 - x1, y2 - y1) * 0.25))
        boxes.append((max(0, x1 - pad_x), max(0, y1 - pad_y), min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)))
    return [(a, b, c, d) for (a, b, c, d) in boxes if c > a and d > b]


def estimate_blur_extent_around_point(
    target_image: Any,
    x1: int,
    y1: int,
    *,
    default_size: int = 96,
) -> int:
    """Estimate blurred face width/height anchored near top-left `(x1, y1)` using gradient drop."""
    import numpy as np

    w_img, h_img = target_image.size
    max_probe = max(64, min(320, w_img - x1, h_img - y1))
    if max_probe < 32:
        return default_size
    patch = np.asarray(target_image.convert("L").crop((x1, y1, x1 + max_probe, y1 + max_probe)), dtype=np.float32)
    gx = np.abs(np.diff(patch, axis=1, prepend=patch[:, :1]))
    gy = np.abs(np.diff(patch, axis=0, prepend=patch[:1, :]))
    grad = gx + gy
    # Gaussian-blurred oval has very low gradient (< ~4.5 per px); find furthest low-gradient radius
    diag = [int(grad[k, k]) for k in range(24, max_probe, 8)]
    if not diag:
        return default_size
    blur_end = 24
    for idx, val in enumerate(diag):
        if val < 6.0:
            blur_end = 24 + idx * 8
    return max(default_size // 2, min(max_probe, blur_end + 16))


def pii_detections_to_latent_mask(
    src_wh: tuple[int, int],
    detections: list[Any] | None,
    *,
    bucket_hw: tuple[int, int],
    center_crop: bool = True,
    vae_scale: int = 16,
    dilate_cells: int = 1,
    target_image: Any | None = None,
) -> torch.Tensor | None:
    """Project source-image PII face blur boxes into a `[1, H/16, W/16]` uint8 keep-mask (1=clean, 0=blurred).

    Returns ``None`` when no masked regions overlap the cropped bucket so clean shards pay 0 disk overhead.
    """
    boxes = parse_pii_detection_boxes(detections, src_wh, target_image=target_image)
    if not boxes:
        return None
    bh, bw = bucket_hw
    scale, _, _, left, top = compute_cover_crop_transform(src_wh[1], src_wh[0], bucket_hw, center_crop=center_crop)
    lh, lw = bh // vae_scale, bw // vae_scale
    keep = torch.ones((1, lh, lw), dtype=torch.float32)
    masked_any = False

    for x1, y1, x2, y2 in boxes:
        bx1 = x1 * scale - left
        by1 = y1 * scale - top
        bx2 = x2 * scale - left
        by2 = y2 * scale - top
        if bx2 <= 0.0 or by2 <= 0.0 or bx1 >= bw or by1 >= bh:
            continue
        ix1 = max(0, min(lw - 1, math.floor(bx1 / vae_scale) - dilate_cells))
        iy1 = max(0, min(lh - 1, math.floor(by1 / vae_scale) - dilate_cells))
        ix2 = max(0, min(lw, math.ceil(bx2 / vae_scale) + dilate_cells))
        iy2 = max(0, min(lh, math.ceil(by2 / vae_scale) + dilate_cells))
        if ix2 > ix1 and iy2 > iy1:
            keep[:, iy1:iy2, ix1:ix2] = 0.0
            masked_any = True

    if not masked_any:
        return None
    return keep.to(torch.uint8)


def build_loraplus_dora_param_groups(
    model: torch.nn.Module,
    *,
    base_lr: float,
    loraplus_lr_ratio: float = 4.0,
    magnitude_lr_scale: float = 1.0,
    weight_decay: float = 0.01,
    magnitude_weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Split trainable PEFT DoRA/LoRA parameters into 3 optimization groups:

    1. ``lora_A`` / other adapter inputs: ``lr = base_lr``, ``weight_decay = weight_decay``.
    2. ``lora_B`` (LoRA+, Hayou et al. ICML 2024): ``lr = base_lr * loraplus_lr_ratio``, ``weight_decay = weight_decay``.
    3. ``lora_magnitude_vector`` (and 1D bias/norm params): ``lr = base_lr * magnitude_lr_scale``,
       ``weight_decay = magnitude_weight_decay`` (default ``0.0`` to protect ``||W_0||`` norms).
    """
    group_a: list[torch.nn.Parameter] = []
    group_b: list[torch.nn.Parameter] = []
    group_mag: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "lora_magnitude_vector" in lname or param.ndim <= 1:
            group_mag.append(param)
        elif "lora_b" in lname or "lora_embedding_b" in lname:
            group_b.append(param)
        else:
            group_a.append(param)

    param_groups: list[dict[str, Any]] = []
    if group_a:
        param_groups.append({"params": group_a, "lr": base_lr, "weight_decay": weight_decay, "name": "lora_A"})
    if group_b:
        param_groups.append(
            {
                "params": group_b,
                "lr": base_lr * loraplus_lr_ratio,
                "weight_decay": weight_decay,
                "name": "lora_B_loraplus",
            }
        )
    if group_mag:
        param_groups.append(
            {
                "params": group_mag,
                "lr": base_lr * magnitude_lr_scale,
                "weight_decay": magnitude_weight_decay,
                "name": "dora_magnitude_nodecay",
            }
        )
    return param_groups


class CpuEmaShadow:
    """CPU-pinned FP32 Exponential Moving Average shadow over trainable adapter weights."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        decay: float = 0.999,
        warmup_steps: int = 500,
    ) -> None:
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self._named_params: list[tuple[str, torch.nn.Parameter]] = [
            (n, p) for n, p in model.named_parameters() if p.requires_grad
        ]
        self._shadow: dict[str, torch.Tensor] = {
            n: p.detach().to(device="cpu", dtype=torch.float32).clone()
            for n, p in self._named_params
        }
        self._backup: dict[str, tuple[torch.Tensor, torch.device, torch.dtype]] | None = None

    def current_decay(self, step: int) -> float:
        if self.decay <= 0.0:
            return 0.0
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return min(self.decay, (1.0 + step) / (10.0 + step))
        return self.decay

    @torch.no_grad()
    def update(self, step: int) -> float:
        d = self.current_decay(step)
        if d <= 0.0:
            return 0.0
        one_minus_d = 1.0 - d
        for name, param in self._named_params:
            src = param.detach().to(device="cpu", dtype=torch.float32)
            self._shadow[name].mul_(d).add_(src, alpha=one_minus_d)
        return d

    @torch.no_grad()
    def swap_in(self) -> None:
        if self._backup is not None:
            raise RuntimeError("EMA weights are already swapped in")
        self._backup = {}
        for name, param in self._named_params:
            self._backup[name] = (param.detach().clone(), param.device, param.dtype)
            param.data.copy_(self._shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self) -> None:
        if self._backup is None:
            return
        for name, param in self._named_params:
            orig, dev, dt = self._backup[name]
            param.data.copy_(orig.to(device=dev, dtype=dt))
        self._backup = None

    def save_state_dict(self, path: str | Path) -> None:
        """Persist FP32 EMA shadow tensors for exact training resume."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp")
        torch.save(self._shadow, tmp_path)
        tmp_path.replace(out_path)

    def load_state_dict(self, path: str | Path) -> bool:
        """Restore FP32 EMA shadow tensors if compatible with current parameters."""
        src_path = Path(path)
        if not src_path.is_file():
            return False
        state = torch.load(src_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            return False
        restored = 0
        for name in self._shadow:
            if name in state and isinstance(state[name], torch.Tensor):
                self._shadow[name].copy_(state[name].to(device="cpu", dtype=torch.float32))
                restored += 1
        return restored > 0


def resolve_lora_target_modules(
    model: torch.nn.Module,
    requested_targets: list[str],
) -> list[str]:
    """Resolve requested LoRA/DoRA module suffixes against real `nn.Linear` submodules.

    Preserves exact target strings when present in ``model`` and remaps legacy
    ``img_mlp.{gate_layer,proj,out}`` aliases to actual ``img_mlp.*`` linear leaf
    names (e.g. ``img_mlp.net.0.proj``, ``img_mlp.net.2``) when the exact alias does
    not appear in a diffuser checkout.
    """
    linear_names = [
        name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    if not linear_names:
        return list(requested_targets)

    resolved: list[str] = []
    img_mlp_fallback: list[str] = []
    for name in linear_names:
        if "img_mlp." in name:
            suffix = "img_mlp." + name.split("img_mlp.", 1)[1]
            if suffix not in img_mlp_fallback:
                img_mlp_fallback.append(suffix)

    for tgt in requested_targets:
        matched = any(name == tgt or name.endswith(f".{tgt}") for name in linear_names)
        if matched:
            if tgt not in resolved:
                resolved.append(tgt)
        elif tgt.startswith("img_mlp.") and img_mlp_fallback:
            for fb in img_mlp_fallback:
                if fb not in resolved:
                    resolved.append(fb)
        else:
            log.warning("lora_target_module_not_found_in_model", extra={"target": tgt})

    return resolved


def encode_vae_latents_qwen_or_standard(
    vae: torch.nn.Module,
    pixel_values: torch.Tensor,
    *,
    sample: bool = True,
) -> torch.Tensor:
    """Encode `[-1, 1]` `[B, C, H, W]` images for `AutoencoderKLQwenImage21` (5D + per-channel stats) or 4D VAEs."""
    px = pixel_values.to(dtype=vae.dtype)
    conv_in = getattr(getattr(vae, "encoder", None), "conv_in", None)
    expected_in_ch = int(getattr(conv_in, "in_channels", getattr(vae.config, "in_channels", px.shape[1])))
    if px.ndim == 4 and expected_in_ch == 4 and px.shape[1] == 3:
        px = torch.cat([px, torch.ones_like(px[:, :1])], dim=1)

    has_qwen_stats = hasattr(vae.config, "latents_mean") and hasattr(vae.config, "latents_std")
    if px.ndim == 4 and has_qwen_stats:
        px_in = px.unsqueeze(2)
    else:
        px_in = px

    dist = vae.encode(px_in).latent_dist
    latents = dist.sample() if sample else dist.mode()

    if has_qwen_stats:
        z_dim = int(getattr(vae.config, "z_dim", latents.shape[1]))
        mean = torch.tensor(vae.config.latents_mean, dtype=latents.dtype, device=latents.device).view(
            1, z_dim, 1, 1, 1
        )
        inv_std = (1.0 / torch.tensor(vae.config.latents_std, dtype=latents.dtype, device=latents.device)).view(
            1, z_dim, 1, 1, 1
        )
        return (latents - mean) * inv_std

    shift_factor = getattr(vae.config, "shift_factor", 0.0) or 0.0
    scaling_factor = getattr(vae.config, "scaling_factor", 1.0) or 1.0
    return (latents - shift_factor) * scaling_factor


def infer_lora_config_from_checkpoint(
    ckpt_dir: str | Path,
    *,
    fallback_rank: int = 64,
    fallback_alpha: int = 32,
    fallback_use_dora: bool = True,
    fallback_use_rslora: bool = True,
) -> tuple[int, int, bool, bool, dict[str, torch.Tensor]]:
    """Load `.safetensors` weights and resolve true `(rank, lora_alpha, use_dora, use_rslora)`."""
    import json

    from safetensors.torch import load_file

    cdir = Path(ckpt_dir)
    ckpt_file = next(cdir.glob("*.safetensors"), None)
    if ckpt_file is None:
        raise FileNotFoundError(f"No .safetensors LoRA checkpoint found in {cdir}")
    state = {k.removeprefix("transformer."): v for k, v in load_file(str(ckpt_file)).items()}

    rank = int(fallback_rank)
    has_lora_a = False
    for key, val in state.items():
        if "lora_a" in key.lower() and val.ndim == 2:
            rank = int(min(val.shape))
            has_lora_a = True
            break
    if not has_lora_a:
        for val in state.values():
            if val.ndim == 2:
                rank = int(min(val.shape))
                break

    alpha = int(fallback_alpha)
    has_magnitude = any("lora_magnitude_vector" in k.lower() for k in state)
    use_dora = has_magnitude if state else bool(fallback_use_dora)
    use_rslora = bool(fallback_use_rslora)

    adapter_cfg_p = cdir / "adapter_config.json"
    if adapter_cfg_p.is_file():
        try:
            acfg = json.loads(adapter_cfg_p.read_text(encoding="utf-8"))
            if acfg.get("r") and not has_lora_a:
                rank = int(acfg["r"])
            if acfg.get("lora_alpha"):
                alpha = int(acfg["lora_alpha"])
            if "use_dora" in acfg and not state:
                use_dora = bool(acfg["use_dora"])
            if "use_rslora" in acfg:
                use_rslora = bool(acfg["use_rslora"])
        except (OSError, ValueError, TypeError):
            pass

    manifest_p = cdir / "manifest.json"
    if manifest_p.is_file():
        try:
            meta = json.loads(manifest_p.read_text(encoding="utf-8"))
            if meta.get("rank") and not has_lora_a:
                rank = int(meta["rank"])
            if meta.get("lora_alpha"):
                alpha = int(meta["lora_alpha"])
            if "use_dora" in meta and not state:
                use_dora = bool(meta["use_dora"])
            if "use_rslora" in meta and meta["use_rslora"] is not None:
                use_rslora = bool(meta["use_rslora"])
        except (OSError, ValueError, TypeError):
            pass
    elif not adapter_cfg_p.is_file() and rank != int(fallback_rank):
        alpha = max(1, rank // 2)

    return rank, alpha, use_dora, use_rslora, state


def save_peft_adapter_config_if_missing(
    save_dir: str | Path,
    unwrapped_model: Any,
    adapter_name: str = "default",
    *,
    fallback_rank: int = 64,
    fallback_alpha: int = 32,
    fallback_use_dora: bool = True,
    fallback_use_rslora: bool = True,
) -> Path | None:
    """Persist PEFT ``adapter_config.json`` (rank, alpha, use_dora, use_rslora) if Diffusers omitted it."""
    import json

    out_dir = Path(save_dir)
    cfg_file = out_dir / "adapter_config.json"
    if cfg_file.is_file():
        return cfg_file
    peft_map = getattr(unwrapped_model, "peft_config", None) or {}
    cfg_obj = peft_map.get(adapter_name) or peft_map.get("default")
    if cfg_obj is None and len(peft_map) == 1:
        cfg_obj = next(iter(peft_map.values()))
    if cfg_obj is None:
        return None
    raw_targets = getattr(cfg_obj, "target_modules", []) or []
    targets = [raw_targets] if isinstance(raw_targets, str) else sorted(raw_targets)
    payload = {
        "peft_type": "LORA",
        "r": int(getattr(cfg_obj, "r", fallback_rank)),
        "lora_alpha": int(getattr(cfg_obj, "lora_alpha", fallback_alpha)),
        "use_dora": bool(getattr(cfg_obj, "use_dora", fallback_use_dora)),
        "use_rslora": bool(getattr(cfg_obj, "use_rslora", fallback_use_rslora)),
        "target_modules": targets,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cfg_file


def load_lora_adapter_into_transformer(
    transformer: Any,
    ckpt_dir: str | Path,
    *,
    adapter_name: str = "default",
    fallback_rank: int = 64,
    fallback_alpha: int = 32,
    fallback_use_dora: bool = True,
    fallback_use_rslora: bool = True,
    requested_targets: list[str] | None = None,
) -> tuple[int, int, bool, bool]:
    """Attach a saved PEFT LoRA/DoRA/rsLoRA adapter explicitly without losing ``use_rslora`` or ``use_dora``."""
    from peft import LoraConfig, set_peft_model_state_dict

    ckpt_rank, ckpt_alpha, ckpt_use_dora, ckpt_use_rslora, cleaned_state = (
        infer_lora_config_from_checkpoint(
            ckpt_dir,
            fallback_rank=fallback_rank,
            fallback_alpha=fallback_alpha,
            fallback_use_dora=fallback_use_dora,
            fallback_use_rslora=fallback_use_rslora,
        )
    )
    if not cleaned_state or not hasattr(transformer, "add_adapter"):
        raise ValueError(f"Adapter at {ckpt_dir} has no safetensors weights or transformer lacks add_adapter()")

    module_prefixes = {k.split(".lora_", 1)[0] for k in cleaned_state if ".lora_" in k}
    known_mods = [n for n, m in transformer.named_modules() if isinstance(m, torch.nn.Linear)]
    targets = [
        n
        for n in known_mods
        if any(n == mp or n.endswith(f".{mp}") or mp.endswith(f".{n}") for mp in module_prefixes)
    ]
    if not targets:
        targets = resolve_lora_target_modules(
            transformer,
            requested_targets
            or ["to_q", "to_k", "to_v", "to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.out"],
        )

    lora_cfg = LoraConfig(
        r=ckpt_rank,
        lora_alpha=ckpt_alpha,
        lora_dropout=0.0,
        init_lora_weights="gaussian",
        use_dora=ckpt_use_dora,
        use_rslora=ckpt_use_rslora,
        target_modules=targets,
    )
    transformer.add_adapter(lora_cfg, adapter_name=adapter_name)
    set_peft_model_state_dict(transformer, cleaned_state, adapter_name=adapter_name)
    if hasattr(transformer, "set_adapter"):
        transformer.set_adapter(adapter_name)
    return ckpt_rank, ckpt_alpha, ckpt_use_dora, ckpt_use_rslora



