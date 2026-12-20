# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Curated retrieval evaluation corpus and runner."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.migrations import run_migrations
from localmind.database.repositories import Repository
from localmind.embeddings.service import EmbeddingService
from localmind.evaluation.metrics import (
    EvalSummary,
    QueryEvalResult,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_results,
)
from localmind.ingestion.service import IngestionService
from localmind.retrieval.hybrid import RetrievalService, SearchMode
from localmind.retrieval.keyword_search import KeywordSearchEngine
from localmind.retrieval.vector_store import NumpyVectorStore


@dataclass(frozen=True, slots=True)
class EvalDoc:
    key: str
    filename: str
    content: str


@dataclass(frozen=True, slots=True)
class EvalQuery:
    query_id: str
    query: str
    relevant_keys: tuple[str, ...]
    category: str


EVALUATION_DOCUMENTS: tuple[EvalDoc, ...] = (
    EvalDoc(
        key="auth_spec",
        filename="auth_gateway_spec.md",
        content=(
            "# Authentication Gateway Architecture\n\n"
            "All API clients authenticate using short-lived Ed25519 signed bearer tokens.\n"
            "Error code ERR-AUTH-4019 indicates clock skew exceeding 45 seconds.\n"
            "Session tokens expire after 900 seconds and rotate automatically on refresh.\n"
        ),
    ),
    EvalDoc(
        key="vector_engine",
        filename="vector_search_notes.md",
        content=(
            "# Vector Similarity Index Design\n\n"
            "LocalMind normalizes every dense embedding to unit L2 length before disk storage.\n"
            "Exact cosine similarity uses memory-mapped float32 blocks of 4096 rows to keep RAM under 8 GB.\n"
            "The default CPU model BAAI/bge-small-en-v1.5 produces 384-dimensional vectors.\n"
        ),
    ),
    EvalDoc(
        key="backup_runbook",
        filename="sqlite_backup_runbook.txt",
        content=(
            "SQLite WAL Backup Procedure\n\n"
            "Always run PRAGMA wal_checkpoint(TRUNCATE) before copying localmind.db.\n"
            "Foreign keys must remain enabled using PRAGMA foreign_keys = ON.\n"
            "Corrupted or interrupted indexing jobs transition to status 'interrupted' on startup.\n"
        ),
    ),
    EvalDoc(
        key="budget_csv",
        filename="hardware_budget_2026.csv",
        content=(
            "component,target_limit,notes\n"
            "RAM_budget,8192MB,Windows 11 CPU-only laptop target\n"
            "Embedding_batch_size,16,Prevent memory spikes during batch encoding\n"
            "Max_upload_mb,50,Reject oversized uploads before extraction\n"
        ),
    ),
    EvalDoc(
        key="ocr_policy",
        filename="scanned_pdf_policy.md",
        content=(
            "# Scanned PDF Detection Policy\n\n"
            "Image-only PDFs with fewer than 20 selectable characters per page are flagged as scanned.\n"
            "LocalMind refuses silent indexing and notifies the user that OCR preprocessing with Tesseract is needed.\n"
        ),
    ),
    EvalDoc(
        key="citation_rules",
        filename="citation_verification_design.md",
        content=(
            "# Server-Side Citation Verification\n\n"
            "Language model filenames and page numbers are never trusted directly.\n"
            "Only numeric bracket markers [1], [2] that map to retrieved chunk records are retained.\n"
            "Duplicate citations referring to the same document and page are merged cleanly.\n"
        ),
    ),
    EvalDoc(
        key="security_rules",
        filename="privacy_security_controls.md",
        content=(
            "# Privacy and Network Isolation\n\n"
            "The backend server binds exclusively to 127.0.0.1 by default.\n"
            "Path traversal sequences such as '..' and Windows reserved names like CON or NUL are rejected.\n"
            "Document contents and user queries are omitted from logs unless explicitly enabled.\n"
        ),
    ),
    EvalDoc(
        key="reranker_notes",
        filename="ranking_fusion_notes.md",
        content=(
            "# Reciprocal Rank Fusion and Reranking\n\n"
            "Hybrid search fuses dense vector ranks and SQLite FTS5 BM25 ranks with RRF k=60.\n"
            "Optional lexical overlap reranking boosts exact bigram and heading matches on CPU.\n"
        ),
    ),
)

EVALUATION_QUERIES: tuple[EvalQuery, ...] = (
    EvalQuery("q1", "ERR-AUTH-4019 clock skew", ("auth_spec",), "exact_identifier"),
    EvalQuery(
        "q2",
        "How does LocalMind keep vector search RAM low on 8 GB machines?",
        ("vector_engine", "budget_csv"),
        "semantic_multi",
    ),
    EvalQuery("q3", '"wal_checkpoint(TRUNCATE)" backup procedure', ("backup_runbook",), "phrase"),
    EvalQuery(
        "q4", "What happens when a scanned image-only PDF is uploaded?", ("ocr_policy",), "semantic"
    ),
    EvalQuery(
        "q5", "How are LLM hallucinated citations prevented?", ("citation_rules",), "semantic"
    ),
    EvalQuery(
        "q6",
        "Default localhost bind address and path traversal protection",
        ("security_rules",),
        "hybrid",
    ),
    EvalQuery("q7", "Reciprocal Rank Fusion constant k=60 and BM25", ("reranker_notes",), "hybrid"),
    EvalQuery(
        "q8", "Maximum upload megabytes limit and embedding batch size", ("budget_csv",), "tabular"
    ),
    EvalQuery("q9", "Ed25519 bearer token expiration seconds", ("auth_spec",), "keyword_semantic"),
    EvalQuery("q10", "BAAI/bge-small-en-v1.5 vector dimension", ("vector_engine",), "identifier"),
)


def run_benchmark(
    *,
    k: int = 3,
    embedding_provider: str = "hash",
    embedding_cache_dir: Path | None = None,
    modes: tuple[tuple[SearchMode, bool], ...] = (
        ("keyword", False),
        ("semantic", False),
        ("hybrid", False),
        ("hybrid", True),
    ),
) -> list[EvalSummary]:
    """Run deterministic retrieval evaluation over EVALUATION_DOCUMENTS and return measured metrics."""
    with TemporaryDirectory() as tmpdir:
        settings = Settings(
            data_dir=Path(tmpdir),
            embedding_provider=embedding_provider,
            embedding_cache_dir=embedding_cache_dir,
            llm_provider="mock",
            chunk_size=500,
            chunk_overlap=80,
        )
        settings.ensure_directories()
        db = DatabaseManager(settings.db_path)
        run_migrations(db)
        repo = Repository(db)
        emb = EmbeddingService(settings, repo)
        vec = NumpyVectorStore(settings.vectors_dir)
        kw = KeywordSearchEngine(db, repo)
        ingestion = IngestionService(settings=settings, repo=repo, embeddings=emb, vector_store=vec)
        retrieval = RetrievalService(
            settings=settings, repo=repo, embeddings=emb, vector_store=vec, keyword_engine=kw
        )

        key_to_doc_id: dict[str, str] = {}
        for doc in EVALUATION_DOCUMENTS:
            outcome = ingestion.ingest_bytes(
                filename=doc.filename,
                content=doc.content.encode("utf-8"),
                collection_id="default",
            )
            key_to_doc_id[doc.key] = outcome.document.id

        summaries: list[EvalSummary] = []
        for mode, use_rerank in modes:
            label = f"{mode}+rerank" if use_rerank else mode
            per_query: list[QueryEvalResult] = []
            for eq in EVALUATION_QUERIES:
                relevant_ids = {key_to_doc_id[key] for key in eq.relevant_keys}
                t0 = time.perf_counter()
                resp = retrieval.search(eq.query, mode=mode, top_k=k, use_reranker=use_rerank)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                retrieved_doc_ids = [r.chunk.document_id for r in resp.results]
                per_query.append(
                    QueryEvalResult(
                        query_id=eq.query_id,
                        query=eq.query,
                        recall_at_k=recall_at_k(retrieved_doc_ids, relevant_ids, k),
                        precision_at_k=precision_at_k(retrieved_doc_ids, relevant_ids, k),
                        reciprocal_rank=reciprocal_rank(retrieved_doc_ids, relevant_ids),
                        ndcg_at_k=ndcg_at_k(retrieved_doc_ids, relevant_ids, k),
                        latency_ms=round(latency_ms, 3),
                    )
                )
            summaries.append(summarize_results(label, k, per_query))
        return summaries
