"""Aspect-ratio bucketing and crisp UI image resampling for Qwen-Image-2.1 SFT DoRA.

Empirically calibrated against the Krivex UI corpus using Diffusers'
``calculate_dimensions(1024 * 1024, aspect_ratio)`` rounded to 32px
(``2 * vae_scale_factor``) and verified 1:1 against Qwen3-VL vision token
slot counts (``image_pad_mask.sum() == (H // 32) * (W // 32)``).
"""

from __future__ import annotations

import math

from PIL import Image

SIZE_MULTIPLE_OF = 32

# Ordered roughly from square -> standard desktop/mobile -> specialized UI ratios.
# Every tuple is (height, width), matching Diffusers' `height,width;...` convention.
SWEET_SPOT_UI_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),  # 1:1    Square marketing / docs             1.049 MP, 1024 slots
    (768, 1376),   # 16:9   Desktop web / 4K slides            1.057 MP, 1032 slots
    (800, 1280),   # 16:10  Laptop / macOS / admin apps        1.024 MP, 1000 slots
    (896, 1184),   # 4:3    Tablet landscape / classic desktop 1.061 MP, 1036 slots
    (832, 1248),   # 3:2    Landscape cards / editorial        1.038 MP, 1014 slots
    (1184, 896),   # 3:4    Tablet / portrait screens          1.061 MP, 1036 slots
    (1216, 864),   # 1.407  ISO A4 portrait documents          1.051 MP, 1026 slots
    (1248, 832),   # 2:3    Portrait cards                     1.038 MP, 1014 slots
    (1376, 768),   # 9:16   Mobile portrait                    1.057 MP, 1032 slots
    (1504, 672),   # 9:20.1 AndroidControl / iPhone mobile     1.011 MP,  987 slots
    (1664, 640),   # 2.6:1  Tall scrolling Figma / web pages   1.065 MP, 1040 slots
    (672, 1536),   # 2.29:1 Ultra-wide web banners             1.032 MP, 1008 slots
)


def parse_buckets_string(buckets_str: str) -> list[tuple[int, int]]:
    """Parse ``'height,width;...'`` bucket config into validated ``(h, w)`` pairs."""
    buckets: list[tuple[int, int]] = []
    for raw in str(buckets_str).split(";"):
        token = raw.strip()
        if not token:
            continue
        parts = [p.strip() for p in token.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bucket entry must be 'height,width', got {raw!r}")
        h, w = int(parts[0]), int(parts[1])
        if h <= 0 or w <= 0 or (h % SIZE_MULTIPLE_OF) or (w % SIZE_MULTIPLE_OF):
            raise ValueError(
                f"Bucket dimensions must be positive multiples of {SIZE_MULTIPLE_OF}, got {h}x{w}"
            )
        buckets.append((h, w))
    if not buckets:
        raise ValueError("Bucket list cannot be empty")
    return buckets


def format_buckets_string(buckets: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> str:
    """Serialize ``[(h, w), ...]`` back to ``'h,w;...'``."""
    return ";".join(f"{h},{w}" for h, w in buckets)


def pick_bucket(height: int, width: int, buckets: tuple[tuple[int, int], ...] | list[tuple[int, int]]) -> tuple[int, int]:
    """Select the minimum-distortion bucket using symmetric log-aspect-ratio distance.

    Minimizing ``|log((h / w) / (bh / bw))|`` treats portrait and landscape distortion
    symmetrically and strictly minimizes cover-resize crop loss.
    """
    if not buckets:
        raise ValueError("buckets cannot be empty")
    target_ar = max(1, height) / max(1, width)
    return min(
        buckets,
        key=lambda bh_bw: abs(math.log(target_ar / (bh_bw[0] / bh_bw[1]))),
    )


def compute_cover_crop_transform(
    src_h: int,
    src_w: int,
    bucket_hw: tuple[int, int],
    *,
    center_crop: bool = True,
) -> tuple[float, int, int, int, int]:
    """Compute `(scale, resized_w, resized_h, crop_left, crop_top)` for cover-resize + crop."""
    bh, bw = bucket_hw
    iw = max(1, int(src_w))
    ih = max(1, int(src_h))
    scale = max(bh / ih, bw / iw)
    nw = max(bw, round(iw * scale))
    nh = max(bh, round(ih * scale))
    left = max(0, (nw - bw) // 2)
    top = max(0, (nh - bh) // 2) if center_crop else 0
    return scale, nw, nh, left, top


def _cover_resize_and_crop(
    image: Image.Image,
    bucket_hw: tuple[int, int],
    *,
    is_wireframe: bool = False,
    center_crop: bool = True,
) -> Image.Image:
    """Cover-resize RGBA image to bucket and deterministically center-crop."""
    bh, bw = bucket_hw
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    iw, ih = rgba.size
    scale, nw, nh, left, top = compute_cover_crop_transform(
        ih, iw, bucket_hw, center_crop=center_crop
    )

    if nw == iw and nh == ih:
        resized = rgba
    elif is_wireframe:
        # Bicubic avoids ringing/halos on crisp 1px TrueType wireframe strokes
        resized = rgba.resize((nw, nh), Image.Resampling.BICUBIC)
    elif scale < 1.0:
        # Lanczos preserves crisp high-DPI downsampled UI typography
        resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    else:
        resized = rgba.resize((nw, nh), Image.Resampling.BICUBIC)

    if nw == bw and nh == bh:
        return resized if resized is not image else resized.copy()

    cropped = resized.crop((left, top, left + bw, top + bh))
    if resized is not rgba:
        resized.close()
    if rgba is not image:
        rgba.close()
    return cropped


def resize_and_crop_pair(
    target_img: Image.Image,
    cond_img: Image.Image,
    bucket_hw: tuple[int, int],
    *,
    center_crop: bool = True,
) -> tuple[Image.Image, Image.Image]:
    """Deterministically fit `(target_img, cond_img)` to `bucket_hw` while keeping pixel alignment."""
    target_out = _cover_resize_and_crop(
        target_img, bucket_hw, is_wireframe=False, center_crop=center_crop
    )
    cond_out = _cover_resize_and_crop(
        cond_img, bucket_hw, is_wireframe=True, center_crop=center_crop
    )
    return target_out, cond_out
