# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Information retrieval evaluation metrics (Recall@K, Precision@K, MRR, nDCG@K)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class QueryEvalResult:
    query_id: str
    query: str
    recall_at_k: float
    precision_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    latency_ms: float


@dataclass(slots=True)
class EvalSummary:
    mode: str
    k: int
    num_queries: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_query: list[QueryEvalResult]


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Fraction of relevant documents retrieved in unique top-k ranked documents."""
    if not relevant_doc_ids or k <= 0:
        return 0.0
    unique_top = list(dict.fromkeys(retrieved_doc_ids))[:k]
    hits = sum(1 for doc_id in unique_top if doc_id in relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def precision_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Fraction of unique top-k retrieved documents that are relevant."""
    if k <= 0:
        return 0.0
    unique_top = list(dict.fromkeys(retrieved_doc_ids))[:k]
    if not unique_top:
        return 0.0
    hits = sum(1 for doc_id in unique_top if doc_id in relevant_doc_ids)
    return hits / len(unique_top)


def reciprocal_rank(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """1 / rank of the first relevant unique document, or 0.0 if none."""
    unique_docs = list(dict.fromkeys(retrieved_doc_ids))
    for rank, doc_id in enumerate(unique_docs, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Binary Normalized Discounted Cumulative Gain at K over unique document ranks."""
    if not relevant_doc_ids or k <= 0:
        return 0.0
    unique_top = list(dict.fromkeys(retrieved_doc_ids))[:k]
    dcg = 0.0
    for idx, doc_id in enumerate(unique_top, start=1):
        if doc_id in relevant_doc_ids:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def summarize_results(mode: str, k: int, results: list[QueryEvalResult]) -> EvalSummary:
    """Aggregate per-query metrics into dataset summary statistics."""
    n = len(results)
    if n == 0:
        return EvalSummary(
            mode=mode,
            k=k,
            num_queries=0,
            mean_recall_at_k=0.0,
            mean_precision_at_k=0.0,
            mrr=0.0,
            mean_ndcg_at_k=0.0,
            mean_latency_ms=0.0,
            p95_latency_ms=0.0,
            per_query=[],
        )
    latencies = sorted(r.latency_ms for r in results)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return EvalSummary(
        mode=mode,
        k=k,
        num_queries=n,
        mean_recall_at_k=round(sum(r.recall_at_k for r in results) / n, 4),
        mean_precision_at_k=round(sum(r.precision_at_k for r in results) / n, 4),
        mrr=round(sum(r.reciprocal_rank for r in results) / n, 4),
        mean_ndcg_at_k=round(sum(r.ndcg_at_k for r in results) / n, 4),
        mean_latency_ms=round(sum(latencies) / n, 3),
        p95_latency_ms=round(latencies[p95_idx], 3),
        per_query=results,
    )
