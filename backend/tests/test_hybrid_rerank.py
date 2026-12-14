"""Tests for Reciprocal Rank Fusion, hybrid retrieval, and reranker fallback."""

from __future__ import annotations

from localmind.core.config import Settings
from localmind.database.connection import DatabaseManager
from localmind.database.repositories import ChunkRecord, Repository
from localmind.embeddings.service import EmbeddingService
from localmind.ranking.reranker import CrossEncoderReranker, LexicalOverlapReranker, RerankInput
from localmind.ranking.rrf import reciprocal_rank_fusion
from localmind.retrieval.hybrid import RetrievalService
from localmind.retrieval.keyword_search import KeywordSearchEngine
from localmind.retrieval.vector_store import NumpyVectorStore


def test_rrf_fusion_ranking_and_deduplication() -> None:
    fused = reciprocal_rank_fusion(
        semantic_ranks=[("c1", 0.91), ("c2", 0.85), ("c1", 0.70)],
        keyword_ranks=[("c2", 4.5), ("c3", 3.1)],
        rrf_k=60,
    )
    assert [c.chunk_id for c in fused] == ["c2", "c1", "c3"]
    c2 = fused[0]
    assert c2.semantic_rank == 2
    assert c2.keyword_rank == 1
    assert c2.rrf_score > fused[1].rrf_score


def test_cross_encoder_reranker_falls_back_gracefully_to_lexical() -> None:
    chunk_a = ChunkRecord(
        id="ca",
        document_id="d1",
        collection_id="default",
        filename="a.txt",
        source_location="Body",
        page_number=None,
        slide_number=None,
        sheet_name=None,
        section_heading="Overview",
        chunk_position=0,
        text="General notes about files.",
        content_hash="ha",
        char_count=24,
        metadata={},
        created_at="2026-01-01T00:00:00Z",
    )
    chunk_b = ChunkRecord(
        id="cb",
        document_id="d2",
        collection_id="default",
        filename="b.txt",
        source_location="Body",
        page_number=None,
        slide_number=None,
        sheet_name=None,
        section_heading="Vector Search",
        chunk_position=0,
        text="LocalMind uses exact cosine similarity with memory-mapped NumPy arrays.",
        content_hash="hb",
        char_count=70,
        metadata={},
        created_at="2026-01-01T00:00:00Z",
    )
    reranker = CrossEncoderReranker(model_name="nonexistent/local-cross-encoder")
    out = reranker.rerank(
        "exact cosine similarity NumPy",
        [RerankInput(chunk=chunk_a, base_score=0.02), RerankInput(chunk=chunk_b, base_score=0.015)],
        top_n=2,
    )
    assert out[0].chunk_id == "cb"
    assert out[0].provider == "lexical"

    lex = LexicalOverlapReranker()
    lex_out = lex.rerank(
        "exact cosine similarity NumPy",
        [RerankInput(chunk=chunk_a, base_score=0.02), RerankInput(chunk=chunk_b, base_score=0.015)],
        top_n=2,
    )
    assert lex_out[0].chunk_id == "cb"


def test_hybrid_retrieval_diagnostics_and_independent_pools(
    tmp_settings: Settings,
    db_repo: tuple[DatabaseManager, Repository],
) -> None:
    db, repo = db_repo
    emb = EmbeddingService(tmp_settings, repo)
    vec = NumpyVectorStore(tmp_settings.vectors_dir)
    kw = KeywordSearchEngine(db, repo)
    retrieval = RetrievalService(
        settings=tmp_settings,
        repo=repo,
        embeddings=emb,
        vector_store=vec,
        keyword_engine=kw,
    )

    from localmind.ingestion.service import IngestionService

    ing = IngestionService(settings=tmp_settings, repo=repo, embeddings=emb, vector_store=vec)
    ing.ingest_bytes(
        filename="quantum.txt",
        content=b"Quantum entanglement links states instantaneously across measurements.",
    )
    ing.ingest_bytes(
        filename="cooking.txt",
        content=b"Sourdough fermentation relies on wild yeast and lactobacilli starters.",
    )

    resp = retrieval.search("entanglement states", mode="hybrid", top_k=2, use_reranker=True)
    assert resp.results
    assert resp.results[0].chunk.filename == "quantum.txt"
    assert resp.diagnostics["reranker_applied"] is True
    assert resp.diagnostics["rrf_k"] == tmp_settings.rrf_k
