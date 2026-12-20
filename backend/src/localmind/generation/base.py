# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Local LLM provider interfaces."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Normalized chat message passed to local LLM providers."""

    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True, slots=True)
class LLMModelInfo:
    """Metadata describing an installed local LLM model."""

    name: str
    size_bytes: int | None = None
    family: str | None = None
    parameter_size: str | None = None
    modified_at: str | None = None


class LLMProvider(Protocol):
    """Protocol implemented by local generation backends (Ollama, Mock, Extractive)."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def check_connection(self) -> dict[str, Any]: ...

    async def list_models(self) -> list[LLMModelInfo]: ...

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> str: ...

    def stream_generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> AsyncIterator[str]: ...
