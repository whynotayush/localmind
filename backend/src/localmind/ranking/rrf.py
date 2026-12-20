# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Reciprocal Rank Fusion (RRF) for combining heterogeneous ranked lists."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class FusedCandidate:
    """Ranked candidate after Reciprocal Rank Fusion with full rank provenance."""

    chunk_id: str
    rrf_score: float
    semantic_rank: int | None
    semantic_score: float | None
    keyword_rank: int | None
    keyword_score: float | None
    rerank_score: float | None = None
    final_rank: int = 0


def reciprocal_rank_fusion(
    *,
    semantic_ranks: list[tuple[str, float]],
    keyword_ranks: list[tuple[str, float]],
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    keyword_weight: float = 1.0,
) -> list[FusedCandidate]:
    """Fuse semantic and keyword candidate lists using Reciprocal Rank Fusion.

    RRF formula: score(d) = sum_i w_i / (k + rank_i(d))
    Never mixes raw uncalibrated similarity/BM25 scores directly.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1.")

    candidates: dict[str, FusedCandidate] = {}

    for rank, (chunk_id, sim_score) in enumerate(semantic_ranks, start=1):
        contrib = semantic_weight / (rrf_k + rank)
        entry = candidates.get(chunk_id)
        if entry is None:
            candidates[chunk_id] = FusedCandidate(
                chunk_id=chunk_id,
                rrf_score=contrib,
                semantic_rank=rank,
                semantic_score=float(sim_score),
                keyword_rank=None,
                keyword_score=None,
            )
        else:
            # Keep best semantic rank in case duplicate occurred upstream
            if entry.semantic_rank is None:
                entry.rrf_score += contrib
                entry.semantic_rank = rank
                entry.semantic_score = float(sim_score)

    for rank, (chunk_id, kw_score) in enumerate(keyword_ranks, start=1):
        contrib = keyword_weight / (rrf_k + rank)
        entry = candidates.get(chunk_id)
        if entry is None:
            candidates[chunk_id] = FusedCandidate(
                chunk_id=chunk_id,
                rrf_score=contrib,
                semantic_rank=None,
                semantic_score=None,
                keyword_rank=rank,
                keyword_score=float(kw_score),
            )
        else:
            if entry.keyword_rank is None:
                entry.rrf_score += contrib
                entry.keyword_rank = rank
                entry.keyword_score = float(kw_score)

    fused = sorted(
        candidates.values(),
        key=lambda c: (
            -c.rrf_score,
            min(c.semantic_rank or 999999, c.keyword_rank or 999999),
            c.chunk_id,
        ),
    )
    for final_rank, item in enumerate(fused, start=1):
        item.final_rank = final_rank
    return fused
