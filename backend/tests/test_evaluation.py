"""Tests for retrieval evaluation metrics and benchmark dataset runner."""

from __future__ import annotations

from localmind.evaluation.dataset import EVALUATION_QUERIES, run_benchmark
from localmind.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def test_ir_metrics_math() -> None:
    retrieved = ["d2", "d1", "d3", "d1"]
    relevant = {"d1", "d4"}
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert precision_at_k(retrieved, relevant, 3) == 1 / 3
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, 3) < 1.0


def test_retrieval_benchmark_runs_all_modes_and_reports_measured_scores() -> None:
    summaries = run_benchmark(k=3, embedding_provider="hash")
    by_mode = {s.mode: s for s in summaries}
    assert set(by_mode) == {"keyword", "semantic", "hybrid", "hybrid+rerank"}
    for s in summaries:
        assert s.num_queries == len(EVALUATION_QUERIES)
        assert 0.0 <= s.mean_recall_at_k <= 1.0
        assert 0.0 <= s.mrr <= 1.0
        assert 0.0 <= s.mean_ndcg_at_k <= 1.0
        assert s.mean_latency_ms >= 0.0
    # Hybrid should achieve strong recall on the curated evaluation dataset
    assert by_mode["hybrid"].mean_recall_at_k >= 0.7
    assert by_mode["hybrid+rerank"].mean_recall_at_k >= 0.7
