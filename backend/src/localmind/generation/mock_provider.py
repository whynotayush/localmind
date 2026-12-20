# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Deterministic mock and extractive LLM providers for offline tests and LLM-optional mode."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

from localmind.generation.base import ChatMessage, LLMModelInfo

_SOURCE_BLOCK_RE = re.compile(
    r'<retrieved_source\s+ref="\[(\d+)\]"\s+filename="([^"]+)"\s+location="([^"]+)"[^>]*>\s*(.*?)\s*</retrieved_source>',
    re.DOTALL,
)
_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "does",
        "did",
        "can",
        "about",
        "into",
        "have",
        "has",
        "had",
        "were",
        "was",
        "not",
        "your",
        "their",
        "documents",
        "document",
    }
)


class MockLLMProvider:
    """Deterministic grounded responder used for offline testing and mock evaluations."""

    def __init__(self, *, model_name: str = "localmind-mock-grounded") -> None:
        self._model_name = model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return self._model_name

    async def check_connection(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "base_url": "local://mock",
            "available": True,
            "selected_model": self._model_name,
            "selected_model_installed": True,
            "installed_models": [self._model_name],
            "error": None,
        }

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(name=self._model_name, family="mock", parameter_size="0B")]

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> str:
        del temperature, timeout
        user_msg = ""
        for msg in reversed(messages):
            if msg.role == "user":
                user_msg = msg.content
                break

        sources = _SOURCE_BLOCK_RE.findall(user_msg)
        question_part = user_msg.split("Question:", maxsplit=1)[-1].strip()
        q_terms = {t for t in _WORD_RE.findall(question_part.lower()) if t not in _STOPWORDS}

        if not sources:
            return "The indexed documents do not contain enough evidence to answer this question."

        # Select relevant sentences from retrieved sources that match question terms
        findings: list[str] = []
        for ref_num, _filename, _location, body in sources:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
            matched_sentences: list[str] = []
            for sent in sentences:
                s_terms = set(_WORD_RE.findall(sent.lower()))
                if q_terms & s_terms:
                    matched_sentences.append(sent)
            if matched_sentences:
                snippet = " ".join(matched_sentences[:2])
                findings.append(f"{snippet} [{ref_num}]")

        if not findings:
            return "The indexed documents do not contain enough evidence to answer this question."

        return "Based on the indexed sources:\n\n" + "\n".join(f"- {item}" for item in findings[:4])

    async def stream_generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> AsyncIterator[str]:
        full = await self.generate(messages, temperature=temperature, timeout=timeout)
        for token in full.split(" "):
            yield token + " "


class NoneLLMProvider:
    """Explicit retrieval-only provider when no local LLM is configured."""

    @property
    def provider_name(self) -> str:
        return "none"

    @property
    def model_name(self) -> str:
        return "disabled"

    async def check_connection(self) -> dict[str, Any]:
        return {
            "provider": "none",
            "base_url": None,
            "available": False,
            "selected_model": "disabled",
            "selected_model_installed": False,
            "installed_models": [],
            "error": "Generation is disabled (LOCALMIND_LLM_PROVIDER=none). Search and indexing remain active.",
        }

    async def list_models(self) -> list[LLMModelInfo]:
        return []

    async def generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> str:
        del messages, temperature, timeout
        from localmind.core.errors import GenerationError

        raise GenerationError(
            "Local LLM generation is disabled (provider='none'). Use Search or configure Ollama in Settings."
        )

    async def stream_generate(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.1,
        timeout: float = 120.0,
    ) -> AsyncIterator[str]:
        await self.generate(messages, temperature=temperature, timeout=timeout)
        if False:  # pragma: no cover
            yield ""
