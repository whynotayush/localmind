# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Replaceable reranking interface with CPU-safe lexical and optional cross-encoder support."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol

from localmind.database.repositories import ChunkRecord

logger = logging.getLogger("localmind.ranking")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass(slots=True)
class RerankInput:
    chunk: ChunkRecord
    base_score: float


@dataclass(slots=True)
class RerankOutput:
    chunk_id: str
    rerank_score: float
    provider: str


class Reranker(Protocol):
    """Protocol for optional second-stage passage rerankers."""

    @property
    def name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: list[RerankInput],
        *,
        top_n: int,
    ) -> list[RerankOutput]: ...


class LexicalOverlapReranker:
    """Lightweight deterministic CPU reranker combining query coverage, exact phrase, and RRF prior."""

    @property
    def name(self) -> str:
        return "lexical"

    def rerank(
        self,
        query: str,
        candidates: list[RerankInput],
        *,
        top_n: int,
    ) -> list[RerankOutput]:
        if not candidates or top_n <= 0:
            return []

        q_lower = query.strip().lower()
        q_tokens = _TOKEN_RE.findall(q_lower)
        q_set = set(q_tokens)
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(max(0, len(q_tokens) - 1))}

        max_base = max((c.base_score for c in candidates), default=1.0) or 1.0
        scored: list[tuple[float, str]] = []

        for item in candidates:
            text_lower = item.chunk.text.lower()
            heading_lower = (item.chunk.section_heading or "").lower()
            c_tokens = _TOKEN_RE.findall(text_lower)
            c_set = set(c_tokens)
            c_bigrams = {(c_tokens[i], c_tokens[i + 1]) for i in range(max(0, len(c_tokens) - 1))}

            coverage = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            bigram_cov = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            heading_hit = (
                0.15 if (q_set and (q_set & set(_TOKEN_RE.findall(heading_lower)))) else 0.0
            )
            exact_hit = 0.25 if (len(q_lower) >= 6 and q_lower in text_lower) else 0.0
            base_norm = item.base_score / max_base

            final_score = (
                0.45 * base_norm + 0.30 * coverage + 0.15 * bigram_cov + heading_hit + exact_hit
            )
            scored.append((float(final_score), item.chunk.id))

        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [
            RerankOutput(chunk_id=cid, rerank_score=score, provider=self.name)
            for score, cid in scored[:top_n]
        ]


class CrossEncoderReranker:
    """Optional FastEmbed TextCrossEncoder reranker with graceful fallback to lexical."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None
        self._fallback = LexicalOverlapReranker()

    @property
    def name(self) -> str:
        return f"cross-encoder:{self.model_name}"

    def rerank(
        self,
        query: str,
        candidates: list[RerankInput],
        *,
        top_n: int,
    ) -> list[RerankOutput]:
        if not candidates or top_n <= 0:
            return []
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            if self._model is None:
                self._model = TextCrossEncoder(model_name=self.model_name, local_files_only=True)
            passages = [c.chunk.text for c in candidates]
            scores = list(self._model.rerank(query, passages))
            paired = sorted(
                zip(scores, [c.chunk.id for c in candidates], strict=True),
                key=lambda x: (-float(x[0]), x[1]),
            )
            return [
                RerankOutput(chunk_id=cid, rerank_score=float(sc), provider=self.name)
                for sc, cid in paired[:top_n]
            ]
        except Exception as exc:
            logger.info("Cross-encoder reranker unavailable (%s); falling back to lexical.", exc)
            return self._fallback.rerank(query, candidates, top_n=top_n)


def build_reranker(provider: str) -> Reranker:
    """Instantiate configured reranker provider."""
    normalized = provider.lower().strip()
    if normalized == "cross_encoder":
        return CrossEncoderReranker()
    return LexicalOverlapReranker()
