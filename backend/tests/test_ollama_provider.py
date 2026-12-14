"""Tests for OllamaProvider HTTP protocol, streaming, and error states via ASGI/MockTransport."""

from __future__ import annotations

import json

import httpx
import pytest

from localmind.core.errors import GenerationError
from localmind.generation.base import ChatMessage
from localmind.generation.ollama_provider import OllamaProvider


@pytest.mark.asyncio
async def test_ollama_provider_detection_generate_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "llama3.2:3b",
                            "size": 2_000_000_000,
                            "details": {"family": "llama", "parameter_size": "3B"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/chat":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("stream"):
                ndjson = (
                    json.dumps({"message": {"content": "Local "}, "done": False})
                    + "\n"
                    + json.dumps({"message": {"content": "answer [1]"}, "done": True})
                    + "\n"
                )
                return httpx.Response(200, text=ndjson)
            return httpx.Response(200, json={"message": {"content": "Grounded answer [1]"}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    orig_async_client = httpx.AsyncClient

    def patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model_name="llama3.2:3b")
    conn = await provider.check_connection()
    assert conn["available"] is True
    assert conn["selected_model_installed"] is True

    text = await provider.generate([ChatMessage(role="user", content="hi")])
    assert text == "Grounded answer [1]"

    streamed = []
    async for tok in provider.stream_generate([ChatMessage(role="user", content="hi")]):
        streamed.append(tok)
    assert "".join(streamed) == "Local answer [1]"


@pytest.mark.asyncio
async def test_ollama_provider_unreachable_reports_graceful_status() -> None:
    provider = OllamaProvider(base_url="http://127.0.0.1:59999", model_name="llama3.2:3b")
    status = await provider.check_connection()
    assert status["available"] is False
    assert status["error"]
    with pytest.raises(GenerationError):
        await provider.generate([ChatMessage(role="user", content="hi")], timeout=2.0)
