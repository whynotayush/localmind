# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Ollama local HTTP provider with model detection, verification, and streaming."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from localmind.core.errors import GenerationError
from localmind.generation.base import ChatMessage, LLMModelInfo


class OllamaProvider:
    """Async client for local Ollama REST API (default http://127.0.0.1:11434)."""

    def __init__(
        self, *, base_url: str = "http://127.0.0.1:11434", model_name: str = "llama3.2:3b"
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def list_models(self) -> list[LLMModelInfo]:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{self._base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
        except httpx.HTTPError as exc:
            raise GenerationError(
                f"Unable to connect to Ollama at {self._base_url}: {exc}"
            ) from exc

        models: list[LLMModelInfo] = []
        for item in payload.get("models", []):
            details = item.get("details") or {}
            models.append(
                LLMModelInfo(
                    name=str(item.get("name", "")),
                    size_bytes=item.get("size"),
                    family=details.get("family"),
                    parameter_size=details.get("parameter_size"),
                    modified_at=item.get("modified_at"),
                )
            )
        return models

    async def check_connection(self) -> dict[str, Any]:
        try:
            models = await self.list_models()
            installed_names = [m.name for m in models]
            model_installed = self._model_name in installed_names or any(
                m.split(":")[0] == self._model_name for m in installed_names
            )
            return {
                "provider": self.provider_name,
                "base_url": self._base_url,
                "available": True,
                "selected_model": self._model_name,
                "selected_model_installed": model_installed,
                "installed_models": installed_names,
                "error": None
                if model_installed
                else f"Model '{self._model_name}' is not installed in Ollama.",
            }
        except GenerationError as exc:
            return {
                "provider": self.provider_name,
                "base_url": self._base_url,
                "available": False,
                "selected_model": self._model_name,
                "selected_model_installed": False,
                "installed_models": [],
                "error": exc.message,
            }

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> str:
        payload = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature},
        }
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(f"{self._base_url}/api/chat", json=payload)
                if resp.status_code == 404:
                    raise GenerationError(
                        f"Ollama model '{self._model_name}' is not installed. Run 'ollama pull {self._model_name}'."
                    )
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise GenerationError(f"Ollama generation timed out after {timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise GenerationError(f"Ollama request failed at {self._base_url}: {exc}") from exc

        content = str((data.get("message") or {}).get("content", "")).strip()
        if not content:
            raise GenerationError("Ollama returned an empty response.")
        return content

    async def stream_generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> AsyncIterator[str]:
        payload = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {"temperature": temperature},
        }
        try:
            async with (
                httpx.AsyncClient(timeout=timeout) as client,
                client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp,
            ):
                if resp.status_code == 404:
                    raise GenerationError(
                        f"Ollama model '{self._model_name}' is not installed. Run 'ollama pull {self._model_name}'."
                    )
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    token = (chunk.get("message") or {}).get("content")
                    if token:
                        yield str(token)
                    if chunk.get("done"):
                        break
        except httpx.TimeoutException as exc:
            raise GenerationError(f"Ollama streaming timed out after {timeout}s.") from exc
        except httpx.HTTPError as exc:
            raise GenerationError(f"Ollama streaming failed at {self._base_url}: {exc}") from exc
