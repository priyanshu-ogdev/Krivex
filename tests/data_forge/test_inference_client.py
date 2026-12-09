from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import httpx
import pytest

from data_forge.inference.client import InferenceClient


def test_image_encoding_reads_mutated_file_contents(tmp_path: Path) -> None:
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"before redaction")
    _, before = InferenceClient._encode_image(image_path)

    image_path.write_bytes(b"after redaction")
    _, after = InferenceClient._encode_image(image_path)

    assert base64.b64decode(before) == b"before redaction"
    assert base64.b64decode(after) == b"after redaction"


@pytest.mark.asyncio
async def test_complete_batch_bounds_workers_and_preserves_input_order() -> None:
    client = InferenceClient(httpx.AsyncClient(), "test-model", max_concurrent=3)
    active = 0
    peak_active = 0

    async def fake_complete(
        prompt, image_path=None, schema=None, max_tokens=2048, temperature=0.1
    ):
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.001)
        active -= 1
        return {"prompt": prompt}

    client.complete = fake_complete
    try:
        results = await client.complete_batch(
            items=[{"value": str(index)} for index in range(17)],
            prompt_template="{value}",
        )
    finally:
        await client._client.aclose()

    assert peak_active == 3
    assert results == [{"prompt": str(index)} for index in range(17)]


@pytest.mark.asyncio
async def test_build_messages_uses_data_url_under_vllm_or_posix(tmp_path: Path, monkeypatch) -> None:
    img_path = tmp_path / "screen.png"
    from PIL import Image

    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_path)
    monkeypatch.setattr("data_forge.inference.client.sys.platform", "linux")
    client = InferenceClient(
        httpx.AsyncClient(base_url="http://127.0.0.1:8000/v1"),
        "Qwen/Qwen3.5-9B",
    )
    try:
        assert client.is_local is False
        msgs = await client._build_messages("score this", img_path)
        assert msgs[0]["content"][0]["type"] == "text"
        assert msgs[0]["content"][1]["type"] == "image_url"
        img_url = msgs[0]["content"][1]["image_url"]["url"]
        assert img_url.startswith("data:image/") and ";base64," in img_url
    finally:
        await client._client.aclose()


@pytest.mark.asyncio
async def test_complete_batch_forwards_payload_and_retries_validation_error() -> None:
    from pydantic import BaseModel

    class _Simple(BaseModel):
        value: int

    client = InferenceClient(httpx.AsyncClient(), "test-model", max_concurrent=2)
    calls: list[tuple[float, tuple[str, str] | None, int]] = []

    async def fake_complete(
        prompt,
        image_path=None,
        schema=None,
        max_tokens=2048,
        temperature=0.1,
        image_payload=None,
        max_dimension=768,
    ):
        calls.append((temperature, image_payload, max_dimension))
        if len(calls) == 1:
            _Simple.model_validate({"value": "not-an-int"})
        return _Simple(value=7)

    client.complete = fake_complete
    try:
        results = await client.complete_batch(
            items=[{"value": "a", "_image_payload": ("image/jpeg", "abc=")}],
            prompt_template="{value}",
            schema=_Simple,
            temperature=0.2,
            max_dimension=640,
            retry_on_validation_error=1,
        )
    finally:
        await client._client.aclose()

    assert len(results) == 1 and results[0].value == 7
    assert calls == [
        (0.2, ("image/jpeg", "abc="), 640),
        (0.0, ("image/jpeg", "abc="), 640),
    ]


@pytest.mark.asyncio
async def test_complete_batch_passes_repetition_penalty_on_retry_when_supported() -> None:
    from pydantic import BaseModel

    class _Simple(BaseModel):
        value: int

    client = InferenceClient(httpx.AsyncClient(), "test-model", max_concurrent=1)
    seen_extra: list[dict | None] = []

    async def fake_complete(
        prompt,
        image_path=None,
        schema=None,
        max_tokens=2048,
        temperature=0.1,
        extra_body=None,
    ):
        seen_extra.append(extra_body)
        if len(seen_extra) == 1:
            _Simple.model_validate({"value": "bad"})
        return _Simple(value=1)

    client.complete = fake_complete
    try:
        results = await client.complete_batch(
            items=[{"value": "x"}],
            prompt_template="{value}",
            schema=_Simple,
            retry_on_validation_error=1,
        )
    finally:
        await client._client.aclose()

    assert [r.value for r in results] == [1]
    assert seen_extra == [None, {"repetition_penalty": 1.08}]


@pytest.mark.asyncio
async def test_inference_client_uses_json_schema_and_downgrades_on_400() -> None:
    import asyncio
    import json
    from pydantic import BaseModel, Field

    class _Item(BaseModel):
        label: str = Field(..., min_length=2, max_length=20)

    seen_bodies: list[dict] = []
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content)
        seen_bodies.append(body)
        if calls == 1:
            return httpx.Response(400, text="json_schema is not supported by this backend")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"label": "ok"}'}}]})

    transport = httpx.MockTransport(handler)
    shared_sem = asyncio.Semaphore(4)
    async with httpx.AsyncClient(base_url="http://localhost:8000", transport=transport) as http_client:
        client = InferenceClient(http_client, "test-schema-fallback-model", max_concurrent=8, semaphore=shared_sem)
        assert client.semaphore is shared_sem
        res = await client.complete("extract item", schema=_Item)
        assert isinstance(res, _Item) and res.label == "ok"
        res2 = await client.complete("extract item again", schema=_Item)
        assert isinstance(res2, _Item) and res2.label == "ok"

    assert seen_bodies[0]["response_format"]["type"] == "json_schema"
    schema_dict = seen_bodies[0]["response_format"]["json_schema"]["schema"]
    assert "minLength" not in json.dumps(schema_dict)
    assert seen_bodies[1]["response_format"] == {"type": "json_object"}
    assert seen_bodies[2]["response_format"] == {"type": "json_object"}
