"""Image loading, resizing, and format conversion utilities."""

from __future__ import annotations

from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

from PIL import Image

if TYPE_CHECKING:
    import torch

from data_forge.logging_setup import get_logger

log = get_logger("utils.image_utils")


def to_normalized_rgb(im: Image.Image) -> Image.Image:
    """Convert any PIL image safely to 8-bit RGB without clipping 16-bit HDR or blackened alpha."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg

    if im.mode in ("I", "I;16", "I;16B", "I;16L", "F"):
        import numpy as np

        arr = np.asarray(im, dtype=np.float32)
        if arr.size == 0:
            return Image.new("RGB", im.size, (0, 0, 0))
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(arr.min())
        hi = float(arr.max())
        if hi > lo:
            scaled = ((arr - lo) / (hi - lo) * 255.0).clip(0.0, 255.0).astype(np.uint8)
        else:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        return Image.fromarray(scaled, mode="L").convert("RGB")

    return im if im.mode == "RGB" else im.convert("RGB")


def atomic_replace_with_retry(src: Path, dst: Path, *, attempts: int = 10, base_delay_s: float = 0.05) -> None:
    """Atomically replace `dst` with `src`, retrying transient Windows file locks cleanly."""
    import os

    last_err: OSError | None = None
    for attempt in range(max(1, attempts)):
        try:
            os.replace(src, dst)
            return
        except PermissionError as err:
            last_err = err
            if attempt + 1 >= attempts:
                raise
            time.sleep(base_delay_s * (attempt + 1))
        except OSError as err:
            last_err = err
            if os.name == "nt" and attempt + 1 < attempts:
                time.sleep(base_delay_s * (attempt + 1))
                continue
            raise
    if last_err is not None:
        raise last_err


def extract_non_opaque_alpha(im: Image.Image) -> Image.Image | None:
    """Return a copy of the alpha band if the image has partial/full transparency (`alpha < 255`)."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        try:
            alpha = rgba.split()[-1]
            a_min, _ = alpha.getextrema()
            if a_min < 255:
                return alpha.copy()
        finally:
            rgba.close()
    return None


def reattach_alpha_band(
    rgb_img: Image.Image,
    alpha_band: Image.Image | None,
    save_format: str | None,
) -> Image.Image:
    """Re-attach preserved alpha channel when saving to an alpha-capable format (`PNG`/`WEBP`)."""
    if alpha_band is not None and save_format in {"PNG", "WEBP"}:
        rgba = rgb_img.convert("RGBA")
        rgba.putalpha(alpha_band)
        return rgba
    return rgb_img


def load_image(path: Path | str, *, preserve_alpha: bool = False) -> Image.Image:
    """Load an image file, verify data integrity, handle EXIF orientation, and normalize mode.

    Args:
        preserve_alpha: If True, keep transparent images in ``RGBA`` instead of flattening to ``RGB``.

    Raises:
        ValueError: If file is missing or 0 bytes.
        PIL.UnidentifiedImageError / OSError: If image file is corrupt or truncated.
    """
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise ValueError(f"Image file is missing or empty (0 bytes): {p}")

    from PIL import ImageOps
    with Image.open(p) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        img.load()  # Force reading all image chunks to detect truncation or byte corruption immediately
        if preserve_alpha and (
            img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
        ):
            return img.convert("RGBA")
        return img.convert("RGB")



def resize_for_model(
    image: Image.Image,
    max_size: int = 2048,
    min_size: int = 256,
) -> Image.Image:
    """Resize image to fit within model input constraints.

    Preserves aspect ratio. Only downscales if > max_size.
    Upscales only if both dimensions < min_size.
    """
    w, h = image.size

    if w > max_size or h > max_size:
        ratio = min(max_size / w, max_size / h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        return image.resize((new_w, new_h), Image.LANCZOS)

    if w < min_size and h < min_size:
        ratio = min_size / min(w, h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        return image.resize((new_w, new_h), Image.LANCZOS)

    return image


def image_to_tensor(image: Image.Image) -> "torch.Tensor":
    """Convert PIL image to normalized torch tensor (C, H, W), float32."""
    try:
        import torchvision.transforms.functional as TF

        return TF.to_tensor(image)  # (C, H, W), [0, 1]
    except ImportError:
        import numpy as np
        import torch

        arr = np.array(image, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.shape[-1] > 4:
            arr = arr[..., :4]
        return torch.from_numpy(arr.transpose(2, 0, 1))


def normalize_for_vae(
    tensor: "torch.Tensor",
    mean: tuple[float, ...] = (0.5, 0.5, 0.5),
    std: tuple[float, ...] = (0.5, 0.5, 0.5),
) -> "torch.Tensor":
    """Normalize tensor from [0, 1] to [-1, 1] for VAE input and clamp NaNs."""
    import torch
    if (
        tensor.ndim >= 3
        and tensor.shape[0] != len(mean)
        and mean == (0.5, 0.5, 0.5)
        and std == (0.5, 0.5, 0.5)
    ):
        c = int(tensor.shape[0])
        mean = (0.5,) * c
        std = (0.5,) * c
    try:
        import torchvision.transforms.functional as TF

        out = TF.normalize(tensor, mean, std)
    except ImportError:
        mean_t = torch.tensor(mean, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
        out = (tensor - mean_t) / std_t
    return torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)



def pad_to_multiple(
    image: Image.Image,
    multiple: int = 16,
    *,
    pad_mode: str = "black",
) -> Image.Image:
    """Pad image to nearest multiple of `multiple` on both dimensions."""
    w, h = image.size
    new_w = ((w + multiple - 1) // multiple) * multiple
    new_h = ((h + multiple - 1) // multiple) * multiple

    if new_w == w and new_h == h:
        return image

    if pad_mode == "edge":
        try:
            import numpy as np

            arr = np.asarray(image.convert("RGB"))
            pad_right = max(0, new_w - w)
            pad_bottom = max(0, new_h - h)
            padded_arr = np.pad(arr, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="edge")
            return Image.fromarray(padded_arr, mode="RGB")
        except Exception:
            pass

    padded = Image.new("RGB", (new_w, new_h), (0, 0, 0))
    padded.paste(image, (0, 0))
    return padded


def get_image_info(path: Path) -> dict[str, Any]:
    """Get image metadata without fully loading it."""
    try:
        with Image.open(path) as img:
            return {
                "width": img.size[0],
                "height": img.size[1],
                "format": img.format,
                "mode": img.mode,
                "file_size_bytes": path.stat().st_size,
            }
    except Exception as e:
        return {"error": str(e)}
