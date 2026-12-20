"""Run LocalMind retrieval evaluation and synthetic vector search latency benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from localmind.evaluation.dataset import EVALUATION_QUERIES, run_benchmark
from localmind.retrieval.vector_store import NumpyVectorStore


def benchmark_vector_scale(
    *, num_vectors: int = 5000, dim: int = 384, queries: int = 25
) -> dict[str, object]:
    """Measure real memory-mapped NumPy search latency for num_vectors x dim vectors."""
    rng = np.random.default_rng(42)
    with TemporaryDirectory() as tmpdir:
        store = NumpyVectorStore(Path(tmpdir), scan_block_size=4096)
        vecs = rng.normal(size=(num_vectors, dim)).astype(np.float32)
        chunk_ids = [f"c-{i}" for i in range(num_vectors)]
        doc_ids = [f"d-{i // 10}" for i in range(num_vectors)]
        col_ids = ["default"] * num_vectors
        ftypes = ["txt"] * num_vectors

        t_build = time.perf_counter()
        store.upsert(
            chunk_ids=chunk_ids,
            document_ids=doc_ids,
            collection_ids=col_ids,
            file_types=ftypes,
            vectors=vecs,
        )
        build_ms = (time.perf_counter() - t_build) * 1000.0

        latencies: list[float] = []
        for _ in range(queries):
            q = rng.normal(size=(dim,)).astype(np.float32)
            t0 = time.perf_counter()
            store.search(q, top_k=10)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
        return {
            "num_vectors": num_vectors,
            "dimension": dim,
            "upsert_ms": round(build_ms, 2),
            "mean_search_ms": round(sum(latencies) / len(latencies), 3),
            "p95_search_ms": round(p95, 3),
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LocalMind retrieval evaluation and benchmarks"
    )
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--provider", default="hash", choices=["hash", "fastembed"])
    parser.add_argument("--cache-dir", type=Path, default=Path.home() / ".localmind" / "cache")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    summaries = run_benchmark(
        k=args.k,
        embedding_provider=args.provider,
        embedding_cache_dir=args.cache_dir if args.cache_dir.exists() else None,
    )
    vec_bench = benchmark_vector_scale()

    if args.json:
        payload = {
            "queries": len(EVALUATION_QUERIES),
            "k": args.k,
            "provider": args.provider,
            "retrieval_eval": [
                {
                    "mode": s.mode,
                    "recall_at_k": s.mean_recall_at_k,
                    "precision_at_k": s.mean_precision_at_k,
                    "mrr": s.mrr,
                    "ndcg_at_k": s.mean_ndcg_at_k,
                    "mean_latency_ms": s.mean_latency_ms,
                    "p95_latency_ms": s.p95_latency_ms,
                }
                for s in summaries
            ],
            "vector_scale_benchmark": vec_bench,
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        f"LocalMind Retrieval Evaluation (K={args.k}, queries={len(EVALUATION_QUERIES)}, provider={args.provider})"
    )
    print("-" * 82)
    print(
        f"{'Mode':<16} {'Recall@K':>9} {'Prec@K':>9} {'MRR':>9} {'nDCG@K':>9} {'Mean ms':>10} {'P95 ms':>9}"
    )
    for s in summaries:
        print(
            f"{s.mode:<16} {s.mean_recall_at_k:>9.4f} {s.mean_precision_at_k:>9.4f} "
            f"{s.mrr:>9.4f} {s.mean_ndcg_at_k:>9.4f} {s.mean_latency_ms:>10.3f} {s.p95_latency_ms:>9.3f}"
        )
    print("\nVector Scale Benchmark (mmap float32 exact cosine):")
    print(json.dumps(vec_bench, indent=2))


if __name__ == "__main__":
    main()
