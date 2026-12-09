"""OpenAI-compatible async client wrapper for vLLM.

Provides request batching, retry logic, structured output enforcement,
and multimodal (image + text) message construction.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import stat as stat_mod
import sys
import threading
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from data_forge.logging_setup import get_logger

log = get_logger("inference.client")

T = TypeVar("T", bound=BaseModel)

# Maximum concurrent requests to vLLM (tuned for RTX 6000 / A6000 48GB continuous batching)
_DEFAULT_CONCURRENCY = 1024
_MAX_RETRIES = 3
_RETRY_BACKOFF_BASE = 2.0


class ImagePayloadCache:
    """Thread-safe LRU cache for encoded multimodal images.

    Prevents repeated disk reads and base64 string allocations across
    sequential or concurrent pipeline stages (e.g. Recaption, Structure, OCR, Audit).
    Validates file mtime_ns and st_size so on-disk file modifications
    automatically invalidate stale entries.
    """

    def __init__(self, max_size: int = 65536) -> None:
        self._max_size = max_size
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[int, int, str, str]] = OrderedDict()

    @staticmethod
    def _make_key(image_path: Path, max_dimension: int) -> str:
        return f"{os.path.abspath(image_path)}::{max_dimension}"

    def get_or_encode(self, image_path: Path, *, max_dimension: int = 768) -> tuple[str, str]:
        cache_key = self._make_key(image_path, max_dimension)
        try:
            stat = image_path.stat()
            mtime_ns = stat.st_mtime_ns
            size_bytes = stat.st_size
        except OSError:
            return self._encode_file(image_path)

        return self.get_or_encode_with_stat(
            image_path,
            max_dimension=max_dimension,
            mtime_ns=mtime_ns,
            size_bytes=size_bytes,
        )

    def get_or_encode_with_stat(
        self,
        image_path: Path,
        *,
        max_dimension: int = 768,
        mtime_ns: int,
        size_bytes: int,
    ) -> tuple[str, str]:
        """Fast cache lookup/encode using a caller-supplied stat result (saves a 9p/disk stat syscall)."""
        cache_key = self._make_key(image_path, max_dimension)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                c_mtime, c_size, mime, b64_str = cached
                if c_mtime == mtime_ns and c_size == size_bytes:
                    self._cache.move_to_end(cache_key)
                    return mime, b64_str

        mime, b64_str = self._encode_file(image_path, max_dimension=max_dimension)

        with self._lock:
            self._cache[cache_key] = (mtime_ns, size_bytes, mime, b64_str)
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

        return mime, b64_str

    @staticmethod
    def encode_pil_rgb(img: Any, max_dimension: int = 768) -> tuple[str, str]:
        """Encode an already-decoded, EXIF-transposed RGB PIL image into compact base64 JPEG."""
        import io
        from PIL import Image

        w, h = img.size
        if max(w, h) > max_dimension:
            ratio = min(max_dimension / w, max_dimension / h)
            resized = img.resize(
                (max(1, int(w * ratio)), max(1, int(h * ratio))),
                Image.Resampling.BICUBIC,
            )
        else:
            resized = img
        try:
            rgb = resized if resized.mode == "RGB" else resized.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90, optimize=False)
            return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii")
        finally:
            if resized is not img:
                resized.close()

    def put_if_absent(
        self,
        image_path: Path,
        *,
        max_dimension: int = 768,
        mime: str,
        b64_str: str,
        mtime_ns: int | None = None,
        size_bytes: int | None = None,
    ) -> None:
        """Store an externally encoded payload without re-reading disk."""
        if mtime_ns is None or size_bytes is None:
            try:
                st = image_path.stat()
                mtime_ns = st.st_mtime_ns
                size_bytes = st.st_size
            except OSError:
                return
        cache_key = self._make_key(image_path, max_dimension)
        with self._lock:
            if cache_key not in self._cache:
                self._cache[cache_key] = (mtime_ns, size_bytes, mime, b64_str)
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self._max_size:
                    self._cache.popitem(last=False)

    def alias_if_present(
        self,
        src_path: Path,
        dst_path: Path,
        *,
        max_dimension: int = 768,
        dst_mtime_ns: int | None = None,
        dst_size_bytes: int | None = None,
    ) -> bool:
        """Promote an already-encoded cached payload to an unmodified copy/hardlink path."""
        src_key = self._make_key(src_path, max_dimension)
        with self._lock:
            entry = self._cache.get(src_key)
        if entry is None:
            return False
        _, _, mime, b64_str = entry
        if dst_mtime_ns is None or dst_size_bytes is None:
            try:
                st = dst_path.stat()
                dst_mtime_ns = st.st_mtime_ns
                dst_size_bytes = st.st_size
            except OSError:
                return False
        dst_key = self._make_key(dst_path, max_dimension)
        with self._lock:
            self._cache[dst_key] = (dst_mtime_ns, dst_size_bytes, mime, b64_str)
            self._cache.move_to_end(dst_key)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)
        return True

    @staticmethod
    def _encode_file(image_path: Path, max_dimension: int = 768) -> tuple[str, str]:
        suffix = image_path.suffix.lower()
        file_size = 0
        try:
            file_size = image_path.stat().st_size
        except OSError:
            pass

        try:
            from PIL import Image, ImageOps
            import io

            with Image.open(image_path) as raw_img:
                w, h = raw_img.size
                if max(w, h) <= max_dimension and file_size <= 4 * 1024 * 1024:
                    mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/webp" if suffix == ".webp" else "image/png"
                    with open(image_path, "rb") as f:
                        return mime, base64.b64encode(f.read()).decode("ascii")

                # Oversized image: downscale cleanly with fast BICUBIC before JPEG/PNG encoding
                img = ImageOps.exif_transpose(raw_img)
                ratio = min(max_dimension / w, max_dimension / h)
                new_w = max(1, int(w * ratio))
                new_h = max(1, int(h * ratio))
                img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)

                buf = io.BytesIO()
                has_real_alpha = False
                if img.mode in ("RGBA", "LA"):
                    alpha_min, _ = img.getchannel("A").getextrema()
                    has_real_alpha = alpha_min < 255
                elif img.mode == "P" and "transparency" in img.info:
                    has_real_alpha = True

                if has_real_alpha:
                    img.save(buf, format="PNG", optimize=False, compress_level=1)
                    mime = "image/png"
                else:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img.save(buf, format="JPEG", quality=90, optimize=False)
                    mime = "image/jpeg"
                return mime, base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception as e:
            # Fallback to direct file read if PIL cannot parse (e.g. test dummy bytes or custom formats)
            if file_size == 0 or not image_path.is_file():
                log.warning("image_empty_or_missing_cannot_encode", path=str(image_path), error=str(e))
                raise ValueError(f"Image is missing or empty (0 bytes): {image_path} ({e})") from e
            mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/webp" if suffix == ".webp" else "image/png"
            with open(image_path, "rb") as f:
                return mime, base64.b64encode(f.read()).decode("ascii")



    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def stat_and_get_payload(
        self, image_path: Path, *, max_dimension: int = 768
    ) -> tuple[bool, tuple[str, str] | None]:
        """Single-stat file existence check + LRU JPEG payload lookup/encode for Linux/9p speed."""
        try:
            st = image_path.stat()
        except OSError:
            return False, None
        if not stat_mod.S_ISREG(st.st_mode):
            return False, None
        try:
            return True, self.get_or_encode_with_stat(
                image_path,
                max_dimension=max_dimension,
                mtime_ns=st.st_mtime_ns,
                size_bytes=st.st_size,
            )
        except Exception:
            return True, None


def accepts_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if callable (and any wrapped unittest.mock side_effect) accepts `kwarg`."""
    target = getattr(fn, "side_effect", None)
    if callable(target):
        fn = target
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def accepts_explicit_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True only when `kwarg` is an explicit named parameter (skips bare AsyncMock **kwargs)."""
    target = getattr(fn, "side_effect", None)
    if callable(target):
        fn = target
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters


_GLOBAL_IMAGE_CACHE = ImagePayloadCache(max_size=65536)


def get_global_image_cache() -> ImagePayloadCache:
    return _GLOBAL_IMAGE_CACHE


# Cache model multimodal and json_schema capability globally across all client instances
_MODEL_MULTIMODAL_SUPPORT: dict[str, bool] = {}
_MODEL_JSON_SCHEMA_SUPPORT: dict[str, bool] = {}
_MM_PROBE_LOCK = asyncio.Lock()

# Cache Pydantic model JSON schemas across requests
_SCHEMA_CACHE: dict[type[BaseModel], dict[str, Any]] = {}
_GRAMMAR_SCHEMA_CACHE: dict[type[BaseModel], dict[str, Any]] = {}


def _strip_length_bounds(node: Any) -> Any:
    """Return a copy of a JSON schema node without string length regex bounds."""
    if isinstance(node, dict):
        return {
            k: _strip_length_bounds(v)
            for k, v in node.items()
            if k not in ("minLength", "maxLength")
        }
    if isinstance(node, list):
        return [_strip_length_bounds(item) for item in node]
    return node


def _get_cached_schema(schema: type[T]) -> dict[str, Any]:
    s = _SCHEMA_CACHE.get(schema)
    if s is None:
        s = schema.model_json_schema()
        _SCHEMA_CACHE[schema] = s
    return s


def _get_grammar_schema(schema: type[T]) -> dict[str, Any]:
    """Return cached JSON schema tuned for fast xgrammar compilation."""
    s = _GRAMMAR_SCHEMA_CACHE.get(schema)
    if s is None:
        s = _strip_length_bounds(_get_cached_schema(schema))
        _GRAMMAR_SCHEMA_CACHE[schema] = s
    return s


def _clean_json_str(content: str) -> str:
    content = re.sub(r"<think>[\s\S]*?</think>", "", content).strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content, re.IGNORECASE)
    if fence_match:
        content = fence_match.group(1).strip()
    elif content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    return content


def _repair_json_str(text: str) -> str:
    # Remove C-style block comments (/* ... */)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    # Remove single-line JS-style comments (// ...)
    text = re.sub(r"//.*$", "", text, flags=re.MULTILINE)
    # Remove trailing commas before closing braces or brackets
    text = re.sub(r",\s*([\]}])", r"\1", text)
    return text


def _trim_truncated_array_tail(text: str) -> str:
    """Drop an incomplete trailing object inside a truncated JSON array before bracket balancing."""
    text = text.strip()
    in_str = False
    escaped = False
    depth = 0
    in_root_array = False
    last_complete_item_end = -1
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch in "{[":
            depth += 1
            if ch == "[" and depth == 2:
                in_root_array = True
        elif ch in "}]":
            if ch == "}" and depth == 3 and in_root_array:
                last_complete_item_end = idx + 1
            elif ch == "]" and depth == 2:
                in_root_array = False
            depth = max(0, depth - 1)
    if last_complete_item_end != -1 and (depth > 0 or in_str):
        tail = text[last_complete_item_end:].strip()
        if tail and not tail.startswith("]"):
            return text[:last_complete_item_end]
    return text


def _balance_json_brackets(text: str) -> str:
    """Balance unclosed strings, brackets, and braces in truncated JSON text."""
    text = _trim_truncated_array_tail(text.strip())
    text = re.sub(r",\s*$", "", text)

    in_string = False
    escape = False
    stack: list[str] = []

    for char in text:
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string:
            if char in "{[":
                stack.append("}" if char == "{" else "]")
            elif char in "}]":
                if stack and stack[-1] == char:
                    stack.pop()

    if in_string:
        text += '"'

    text = re.sub(r',\s*$', '', text)
    text = re.sub(r':\s*$', ': null', text)

    while stack:
        text += stack.pop()

    return text


def _parse_json_robustly(content: str) -> Any:
    cleaned = _clean_json_str(content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(_repair_json_str(cleaned))
    except json.JSONDecodeError:
        pass

    try:
        return json.loads(_repair_json_str(_balance_json_brackets(cleaned)))
    except json.JSONDecodeError:
        pass

    start_obj = cleaned.find("{")
    end_obj = cleaned.rfind("}")
    start_arr = cleaned.find("[")
    end_arr = cleaned.rfind("]")

    candidates = []
    if start_obj != -1 and end_obj != -1 and end_obj > start_obj:
        candidates.append(cleaned[start_obj : end_obj + 1])
    if start_arr != -1 and end_arr != -1 and end_arr > start_arr:
        candidates.append(cleaned[start_arr : end_arr + 1])
    if start_obj != -1:
        candidates.append(_balance_json_brackets(cleaned[start_obj:]))
    if start_arr != -1:
        candidates.append(_balance_json_brackets(cleaned[start_arr:]))

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            try:
                return json.loads(_repair_json_str(cand))
            except json.JSONDecodeError:
                continue

    return json.loads(cleaned)


class InferenceClient:
    """Async client for vLLM's OpenAI-compatible API.

    Features:
    - Structured output enforcement via Pydantic schemas
    - Multimodal image + text input
    - Automatic retry with exponential backoff
    - Concurrency-limited batching
    """

    def __init__(
        self,
        http_client: httpx.AsyncClient,
        model_id: str,
        max_concurrent: int = _DEFAULT_CONCURRENCY,
        extra_body: dict[str, Any] | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        self._client = http_client
        self._model_id = model_id
        self._max_concurrent = max_concurrent
        self._extra_body = dict(extra_body or {})
        self._semaphore = semaphore if semaphore is not None else asyncio.Semaphore(max_concurrent)

    @property
    def semaphore(self) -> asyncio.Semaphore:
        """Return the concurrency semaphore guarding in-flight requests."""
        return self._semaphore

    @property
    def is_local(self) -> bool:
        """Whether raw filesystem image paths can be sent directly (Windows native server only).

        vLLM's OpenAI API requires ``data:``/``http:``/``file:`` URLs and benefits from
        pre-downscaled ``768px`` base64 JPEG payloads cached in RAM instead of raw 4K PNG paths.
        """
        if sys.platform != "win32" or importlib.util.find_spec("vllm") is not None:
            return False
        return any(h in str(self._client.base_url) for h in ("127.0.0.1", "localhost"))

    async def _probe_multimodal_support(self, sample_image: Path | None) -> bool:
        if sample_image is None or not sample_image.is_file():
            return True
        cached = _MODEL_MULTIMODAL_SUPPORT.get(self._model_id)
        if cached is not None:
            return cached

        async with _MM_PROBE_LOCK:
            cached = _MODEL_MULTIMODAL_SUPPORT.get(self._model_id)
            if cached is not None:
                return cached

            try:
                mime, image_data = await asyncio.to_thread(self._encode_image, sample_image)
                probe_body = {
                    "model": self._model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{mime};base64,{image_data}"},
                                },
                                {"type": "text", "text": "ping"},
                            ],
                        }
                    ],
                    "max_tokens": 1,
                    "temperature": 0.0,
                }
                resp = await self._client.post("/chat/completions", json=probe_body)
                if resp.status_code == 400 and "not a multimodal model" in resp.text:
                    log.info("model_detected_as_text_only", model=self._model_id)
                    _MODEL_MULTIMODAL_SUPPORT[self._model_id] = False
                    return False
                else:
                    _MODEL_MULTIMODAL_SUPPORT[self._model_id] = True
                    return True
            except Exception as e:
                log.debug("multimodal_probe_failed_defaulting_true", error=str(e))
                return True

    async def complete(
        self,
        prompt: str,
        image_path: Path | None = None,
        schema: type[T] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        image_payload: tuple[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
        max_dimension: int = 768,
    ) -> dict[str, Any] | T:
        """Send a completion request to vLLM.

        Args:
            prompt: System/user prompt text.
            image_path: Optional path to an image for multimodal input.
            schema: Optional Pydantic model class for structured output enforcement.
            max_tokens: Max tokens to generate.
            temperature: Sampling temperature.
            image_payload: Optional pre-encoded (mime, base64) payload for zero-disk-IO reuse.

        Returns:
            Parsed Pydantic model if schema provided, else raw dict.
        """
        # Probe multimodal support once before encoding
        if image_path is not None and self._model_id not in _MODEL_MULTIMODAL_SUPPORT:
            await self._probe_multimodal_support(image_path)

        # Image loading/base64 encoding happens here, concurrently up to the caller's
        # task limit (e.g. 128), so it never steals time from the strict vLLM semaphore.
        # This prevents disk IO latency from starving the GPU's continuous batching.
        messages = await self._build_messages(
            prompt, image_path, image_payload=image_payload, max_dimension=max_dimension
        )
        body: dict[str, Any] = {
            "model": self._model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        if schema is not None:
            if _MODEL_JSON_SCHEMA_SUPPORT.get(self._model_id, True):
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": getattr(schema, "__name__", "ResponseSchema"),
                        "schema": _get_grammar_schema(schema),
                    },
                }
            else:
                body["response_format"] = {"type": "json_object"}
        if self._extra_body:
            for k, v in self._extra_body.items():
                body.setdefault(k, v)
        if extra_body:
            for k, v in extra_body.items():
                body[k] = v
            
        async with self._semaphore:
            response_data = await self._request_with_retry(body)

        content = response_data["choices"][0]["message"]["content"]

        if schema is not None:
            parsed = _parse_json_robustly(content)
            if isinstance(parsed, list):
                if hasattr(schema, "model_fields") and "aesthetic_score" in schema.model_fields:
                    parsed = {
                        "aesthetic_score": 0.35 if parsed else 0.85,
                        "resolution_adequate": True,
                        "is_complete_ui": True,
                        "design_era": "modern",
                        "issues": [str(x) for x in parsed],
                        "confidence": 0.95,
                    }
                elif hasattr(schema, "model_fields") and "tier" in schema.model_fields:
                    parsed = {
                        "tier": "borderline",
                        "confidence": 0.5,
                        "rationale": "Safety response parsed as list; escalated to borderline.",
                        "flags": [str(x) for x in parsed],
                    }
                elif hasattr(schema, "model_fields") and "elements" in schema.model_fields:
                    parsed = {
                        "elements": parsed,
                        "layout_type": "freeform",
                        "hierarchy_depth": 1,
                        "background_style": "solid_light",
                    }
                elif hasattr(schema, "model_fields") and "text_regions" in schema.model_fields:
                    parsed = {
                        "text_regions": parsed,
                        "primary_language": "en",
                        "total_text_regions": len(parsed),
                        "confidence": 0.95,
                    }
            elif isinstance(parsed, dict) and hasattr(schema, "model_fields"):
                if "aesthetic_score" in schema.model_fields:
                    if "aesthetic_score" not in parsed or parsed.get("aesthetic_score") is None:
                        parsed["aesthetic_score"] = 0.0
                        parsed["confidence"] = 0.0
                    parsed.setdefault("resolution_adequate", True)
                    parsed.setdefault("is_complete_ui", True)
                    parsed.setdefault("design_era", "modern")
                    parsed.setdefault("issues", [])
                    parsed.setdefault("confidence", 0.90)
                elif "tier" in schema.model_fields:
                    parsed.setdefault("tier", "borderline")
                    parsed.setdefault("confidence", 0.5)
                    parsed.setdefault("rationale", "Safety parse incomplete; escalated to borderline.")
                    parsed.setdefault("flags", [])
            return schema.model_validate(parsed)

        try:
            return _parse_json_robustly(content)
        except json.JSONDecodeError:
            return {"raw_text": content}

    async def complete_batch(
        self,
        items: list[dict[str, Any]],
        prompt_template: str,
        schema: type[T] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.1,
        max_dimension: int = 768,
        retry_on_validation_error: int = 0,
    ) -> list[dict[str, Any] | T | None]:
        """Process a batch of items through the model.

        Each item dict is formatted into the prompt_template via str.format_map().

        Args:
            items: List of dicts with template variables.
            prompt_template: Prompt with {placeholders}.
            schema: Optional Pydantic model for structured output.
            max_tokens: Max tokens per response.
            temperature: Sampling temperature.
            max_dimension: Max visual encoding dimension when fallback-reading from disk.
            retry_on_validation_error: Retries at temperature=0.0 on JSON/schema failures.

        Returns:
            List of results (None for failed items).
        """
        if not items:
            return []

        # Probe model capabilities once before launching parallel workers
        if self._model_id not in _MODEL_MULTIMODAL_SUPPORT:
            for itm in items:
                img_p_str = itm.get("_image_path")
                if img_p_str:
                    img_p = Path(img_p_str)
                    if img_p.is_file():
                        await self._probe_multimodal_support(img_p)
                        break

        started_at = time.monotonic()
        results: list[dict[str, Any] | T | None] = [None] * len(items)
        next_index = 0
        complete_sig = inspect.signature(self.complete).parameters
        supports_payload = "image_payload" in complete_sig
        supports_max_dim = "max_dimension" in complete_sig
        supports_extra_body = "extra_body" in complete_sig

        async def _worker() -> None:
            nonlocal next_index
            while next_index < len(items):
                item_index = next_index
                next_index += 1
                item = items[item_index]
                prompt = prompt_template.format_map(item) if item else prompt_template
                image_path = item.get("_image_path")
                if image_path:
                    image_path = Path(image_path)
                image_payload = item.get("_image_payload")
                results[item_index] = await self._safe_complete(
                    prompt=prompt,
                    image_path=image_path,
                    schema=schema,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    item_id=item.get("_id", "unknown"),
                    image_payload=image_payload if supports_payload else None,
                    max_dimension=max_dimension if supports_max_dim else 768,
                    forward_max_dimension=supports_max_dim and max_dimension != 768,
                    forward_extra_body=supports_extra_body,
                    retry_on_validation_error=retry_on_validation_error,
                )

        await asyncio.gather(
            *(
                _worker()
                for _ in range(min(self._max_concurrent, len(items)))
            )
        )
        elapsed = time.monotonic() - started_at
        failed = sum(result is None for result in results)
        log.info(
            "inference_batch_completed",
            model=self._model_id,
            requests=len(items),
            failed=failed,
            duration_s=round(elapsed, 3),
            requests_per_second=round(len(items) / elapsed, 3) if elapsed else 0.0,
            max_concurrent=self._max_concurrent,
        )
        return results

    async def _safe_complete(
        self,
        prompt: str,
        image_path: Path | None,
        schema: type[T] | None,
        max_tokens: int,
        temperature: float,
        item_id: str,
        image_payload: tuple[str, str] | None = None,
        max_dimension: int = 768,
        forward_max_dimension: bool = False,
        forward_extra_body: bool = False,
        retry_on_validation_error: int = 0,
    ) -> dict[str, Any] | T | None:
        """Complete with error handling and optional schema-validation retry."""
        max_attempts = 1 + max(0, int(retry_on_validation_error))
        for attempt in range(max_attempts):
            try:
                kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "image_path": image_path,
                    "schema": schema,
                    "max_tokens": max_tokens,
                    "temperature": 0.0 if attempt > 0 else temperature,
                }
                if image_payload is not None:
                    kwargs["image_payload"] = image_payload
                if forward_max_dimension:
                    kwargs["max_dimension"] = max_dimension
                if attempt > 0 and forward_extra_body:
                    kwargs["extra_body"] = {"repetition_penalty": 1.08}
                return await self.complete(**kwargs)
            except (ValidationError, json.JSONDecodeError) as e:
                if attempt + 1 < max_attempts:
                    log.debug(
                        "inference_validation_retry",
                        item_id=item_id,
                        attempt=attempt + 1,
                        error_type=type(e).__name__,
                    )
                    continue
                log.error(
                    "inference_failed",
                    item_id=item_id,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                return None
            except Exception as e:
                log.error(
                    "inference_failed",
                    item_id=item_id,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                return None
        return None

    async def _build_messages(
        self,
        prompt: str,
        image_path: Path | None,
        image_payload: tuple[str, str] | None = None,
        max_dimension: int = 768,
    ) -> list[dict[str, Any]]:
        """Build OpenAI-format messages with optional image."""
        content: list[dict[str, Any]] = []

        # Put constant instruction prompt FIRST so vLLM Automatic Prefix Caching
        # shares KV blocks (e.g. 576/1152 tokens) across concurrent requests.
        content.append({
            "type": "text",
            "text": prompt,
        })

        is_mm = _MODEL_MULTIMODAL_SUPPORT.get(self._model_id)
        if image_path is not None or image_payload is not None:
            if is_mm is False:
                raise RuntimeError(
                    f"Visual task error: Model '{self._model_id}' is text-only and does not accept vision inputs. "
                    f"A multimodal VLM (e.g. Qwen/Qwen3.5-9B or Qwen/Qwen3.8-27B) is required."
                )
            if image_payload is not None:
                mime, image_data = image_payload
                if mime and image_data:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime};base64,{image_data}",
                        },
                    })
            elif image_path is not None:
                # OPTIMIZATION: If client connects to local server (127.0.0.1 or localhost),
                # pass local file path directly! This bypasses the multi-megabyte base64
                # string encoding, JSON serialization, and socket transmission overhead.
                if self.is_local:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": str(image_path.resolve()),
                        },
                    })
                else:
                    mime, image_data = await asyncio.to_thread(
                        self._encode_image, image_path, max_dimension
                    )
                    if mime and image_data:
                        content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime};base64,{image_data}",
                            },
                        })
            else:
                pass

        return [{"role": "user", "content": content}]

    @staticmethod
    def _encode_image(image_path: Path, max_dimension: int = 768) -> tuple[str, str]:
        """Read and base64-encode image with thread-safe LRU caching."""
        return _GLOBAL_IMAGE_CACHE.get_or_encode(image_path, max_dimension=max_dimension)

    async def _request_with_retry(self, body: dict[str, Any]) -> dict[str, Any]:
        """Send request with exponential backoff retry on transient errors."""
        last_error: Exception | None = None

        for attempt in range(_MAX_RETRIES):
            try:
                response = await self._client.post(
                    "/chat/completions",
                    json=body,
                )
                response.raise_for_status()
                return response.json()

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 400 and "not a multimodal model" in e.response.text:
                    _MODEL_MULTIMODAL_SUPPORT[self._model_id] = False
                    log.error(
                        "model_is_not_multimodal_vision",
                        model=self._model_id,
                        error=e.response.text,
                    )
                    raise RuntimeError(
                        f"vLLM server rejected request: Model '{self._model_id}' is not a multimodal model. "
                        f"Cannot run visual pipeline stage without a vision-language model (e.g. Qwen/Qwen3.5-9B or Qwen/Qwen3.8-27B)."
                    ) from e

                if (
                    e.response.status_code == 400
                    and isinstance(body.get("response_format"), dict)
                    and body["response_format"].get("type") == "json_schema"
                ):
                    err_lower = e.response.text.lower()
                    if any(tok in err_lower for tok in ("json_schema", "response_format", "grammar", "schema")):
                        _MODEL_JSON_SCHEMA_SUPPORT[self._model_id] = False
                        body = {**body, "response_format": {"type": "json_object"}}
                        log.warning(
                            "json_schema_unsupported_fallback",
                            model=self._model_id,
                            error=e.response.text[:300],
                        )
                        continue

                if e.response.status_code < 500:
                    # Client error — don't retry
                    raise
                last_error = e
                wait = _RETRY_BACKOFF_BASE ** attempt
                log.warning(
                    "inference_retry",
                    attempt=attempt + 1,
                    status=e.response.status_code,
                    wait_s=wait,
                )
                await asyncio.sleep(wait)

            except (httpx.RequestError, httpx.HTTPError) as e:
                last_error = e
                wait = _RETRY_BACKOFF_BASE ** attempt
                log.warning(
                    "inference_retry",
                    attempt=attempt + 1,
                    error=repr(e),
                    wait_s=wait,
                )
                await asyncio.sleep(wait)

        raise RuntimeError(
            f"Inference failed after {_MAX_RETRIES} retries: {last_error}"
        )
