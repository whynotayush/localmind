# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Hybrid retrieval orchestrator combining semantic, keyword, RRF, and optional reranking."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from localmind.core.config import Settings
from localmind.database.repositories import ChunkRecord, Repository
from localmind.embeddings.service import EmbeddingService
from localmind.ranking.reranker import RerankInput, build_reranker
from localmind.ranking.rrf import FusedCandidate, reciprocal_rank_fusion
from localmind.retrieval.keyword_search import KeywordSearchEngine
from localmind.retrieval.vector_store import VectorHit, VectorIndex

SearchMode = Literal["hybrid", "semantic", "keyword"]


@dataclass(slots=True)
class RetrievedPassage:
    """Retrieved passage enriched with chunk provenance and explainable scoring."""

    chunk: ChunkRecord
    rank: int
    score: float
    semantic_rank: int | None = None
    semantic_score: float | None = None
    keyword_rank: int | None = None
    keyword_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(slots=True)
class SearchResponse:
    """Result returned by RetrievalService with full diagnostic breakdown."""

    mode: SearchMode
    query: str
    results: list[RetrievedPassage]
    diagnostics: dict[str, Any] = field(default_factory=dict)


class RetrievalService:
    """Executes independent semantic/keyword search and explainable RRF hybrid retrieval."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: Repository,
        embeddings: EmbeddingService,
        vector_store: VectorIndex,
        keyword_engine: KeywordSearchEngine,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.embeddings = embeddings
        self.vector_store = vector_store
        self.keyword_engine = keyword_engine

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
        use_reranker: bool | None = None,
        rrf_k: int | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        final_k = top_k or self.settings.final_top_k
        effective_rrf_k = rrf_k or self.settings.rrf_k
        rerank_active = self.settings.reranker_enabled if use_reranker is None else use_reranker

        clean_query = query.strip()
        if not clean_query:
            return SearchResponse(
                mode=mode,
                query=query,
                results=[],
                diagnostics={"total_latency_ms": 0.0, "empty_query": True},
            )

        if mode == "semantic":
            return self._search_semantic_only(
                clean_query,
                top_k=final_k,
                collection_id=collection_id,
                document_ids=document_ids,
                file_types=file_types,
                started_at=t0,
            )

        if mode == "keyword":
            return self._search_keyword_only(
                clean_query,
                top_k=final_k,
                collection_id=collection_id,
                document_ids=document_ids,
                file_types=file_types,
                started_at=t0,
            )

        return self._search_hybrid(
            clean_query,
            top_k=final_k,
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
            rrf_k=effective_rrf_k,
            use_reranker=rerank_active,
            started_at=t0,
        )

    def _search_semantic_only(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None,
        document_ids: list[str] | None,
        file_types: list[str] | None,
        started_at: float,
    ) -> SearchResponse:
        self.embeddings.check_index_compatibility(vector_count=self.vector_store.count)
        q_vec = self.embeddings.embed_query(query)
        hits, vec_diag = self.vector_store.search(
            q_vec,
            top_k=top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
        )
        chunk_map = self.repo.get_chunks_by_ids([h.chunk_id for h in hits])
        results: list[RetrievedPassage] = []
        for hit in hits:
            chunk = chunk_map.get(hit.chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievedPassage(
                    chunk=chunk,
                    rank=len(results) + 1,
                    score=hit.score,
                    semantic_rank=hit.rank,
                    semantic_score=hit.score,
                )
            )
        return SearchResponse(
            mode="semantic",
            query=query,
            results=results,
            diagnostics={
                "total_latency_ms": round((time.perf_counter() - started_at) * 1000.0, 3),
                "vector": vec_diag,
                "reranker_applied": False,
            },
        )

    def _search_keyword_only(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None,
        document_ids: list[str] | None,
        file_types: list[str] | None,
        started_at: float,
    ) -> SearchResponse:
        hits, kw_diag = self.keyword_engine.search(
            query,
            top_k=top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
        )
        chunk_map = self.repo.get_chunks_by_ids([h.chunk_id for h in hits])
        results: list[RetrievedPassage] = []
        for hit in hits:
            chunk = chunk_map.get(hit.chunk_id)
            if chunk is None:
                continue
            results.append(
                RetrievedPassage(
                    chunk=chunk,
                    rank=len(results) + 1,
                    score=hit.score,
                    keyword_rank=hit.rank,
                    keyword_score=hit.score,
                )
            )
        return SearchResponse(
            mode="keyword",
            query=query,
            results=results,
            diagnostics={
                "total_latency_ms": round((time.perf_counter() - started_at) * 1000.0, 3),
                "keyword": kw_diag,
                "reranker_applied": False,
            },
        )

    def _search_hybrid(
        self,
        query: str,
        *,
        top_k: int,
        collection_id: str | None,
        document_ids: list[str] | None,
        file_types: list[str] | None,
        rrf_k: int,
        use_reranker: bool,
        started_at: float,
    ) -> SearchResponse:
        sem_limit = max(top_k, self.settings.semantic_candidates)
        kw_limit = max(top_k, self.settings.keyword_candidates)

        # 1. Semantic retrieval (with explicit compatibility check)
        sem_hits: list[VectorHit] = []
        vec_diag: dict[str, Any] = {"skipped": False}
        if self.vector_store.count > 0:
            self.embeddings.check_index_compatibility(vector_count=self.vector_store.count)
            q_vec = self.embeddings.embed_query(query)
            sem_hits, vec_diag = self.vector_store.search(
                q_vec,
                top_k=sem_limit,
                collection_id=collection_id,
                document_ids=document_ids,
                file_types=file_types,
            )
        else:
            vec_diag = {"latency_ms": 0.0, "scanned_vectors": 0, "total_vectors": 0}

        # 2. Keyword BM25 retrieval
        kw_hits, kw_diag = self.keyword_engine.search(
            query,
            top_k=kw_limit,
            collection_id=collection_id,
            document_ids=document_ids,
            file_types=file_types,
        )

        # 3. Reciprocal Rank Fusion
        fused: list[FusedCandidate] = reciprocal_rank_fusion(
            semantic_ranks=[(h.chunk_id, h.score) for h in sem_hits],
            keyword_ranks=[(h.chunk_id, h.score) for h in kw_hits],
            rrf_k=rrf_k,
        )

        # Deduplicate near-identical chunk contents while keeping highest-ranked instance
        pool_limit = max(top_k, self.settings.reranker_candidates) if use_reranker else top_k
        fused_ids = [c.chunk_id for c in fused]
        chunk_map = self.repo.get_chunks_by_ids(fused_ids)

        deduped_fused: list[FusedCandidate] = []
        seen_hashes: set[str] = set()
        duplicates_removed = 0
        for candidate in fused:
            chunk = chunk_map.get(candidate.chunk_id)
            if chunk is None:
                continue
            if chunk.content_hash in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(chunk.content_hash)
            deduped_fused.append(candidate)
            if len(deduped_fused) >= pool_limit:
                break

        # 4. Optional reranking
        rerank_provider_used: str | None = None
        rerank_latency_ms = 0.0
        final_candidates = deduped_fused[:top_k]

        if use_reranker and deduped_fused:
            r_t0 = time.perf_counter()
            reranker = build_reranker(self.settings.reranker_provider)
            rerank_inputs = [
                RerankInput(chunk=chunk_map[c.chunk_id], base_score=c.rrf_score)
                for c in deduped_fused
            ]
            reranked = reranker.rerank(query, rerank_inputs, top_n=top_k)
            rerank_latency_ms = round((time.perf_counter() - r_t0) * 1000.0, 3)

            if reranked:
                rerank_provider_used = reranked[0].provider
                by_id = {c.chunk_id: c for c in deduped_fused}
                ordered: list[FusedCandidate] = []
                for out in reranked:
                    cand = by_id.get(out.chunk_id)
                    if cand is not None:
                        cand.rerank_score = out.rerank_score
                        ordered.append(cand)
                final_candidates = ordered

        results: list[RetrievedPassage] = []
        for rank, cand in enumerate(final_candidates, start=1):
            chunk = chunk_map[cand.chunk_id]
            score = cand.rerank_score if cand.rerank_score is not None else cand.rrf_score
            results.append(
                RetrievedPassage(
                    chunk=chunk,
                    rank=rank,
                    score=score,
                    semantic_rank=cand.semantic_rank,
                    semantic_score=cand.semantic_score,
                    keyword_rank=cand.keyword_rank,
                    keyword_score=cand.keyword_score,
                    rrf_score=cand.rrf_score,
                    rerank_score=cand.rerank_score,
                )
            )

        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 3)
        return SearchResponse(
            mode="hybrid",
            query=query,
            results=results,
            diagnostics={
                "total_latency_ms": elapsed_ms,
                "rrf_k": rrf_k,
                "semantic_candidates": len(sem_hits),
                "keyword_candidates": len(kw_hits),
                "fused_candidates": len(fused),
                "duplicates_removed": duplicates_removed,
                "reranker_applied": rerank_provider_used is not None,
                "reranker_provider": rerank_provider_used,
                "rerank_latency_ms": rerank_latency_ms,
                "vector": vec_diag,
                "keyword": kw_diag,
            },
        )
