# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Retrieval evaluation metrics and benchmark suite."""

from localmind.evaluation.dataset import EVALUATION_DOCUMENTS, EVALUATION_QUERIES, run_benchmark
from localmind.evaluation.metrics import (
    EvalSummary,
    QueryEvalResult,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_results,
)

__all__ = [
    "EVALUATION_DOCUMENTS",
    "EVALUATION_QUERIES",
    "EvalSummary",
    "QueryEvalResult",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "run_benchmark",
    "summarize_results",
]
