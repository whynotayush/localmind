# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Semantic, keyword, and hybrid search routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import SearchRequest
from localmind.citations.validator import format_display_label, make_excerpt

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("")
async def search_knowledge(
    body: SearchRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    resp = container.retrieval.search(
        body.query,
        mode=body.mode,
        top_k=body.top_k,
        collection_id=body.collection_id,
        document_ids=body.document_ids,
        file_types=body.file_types,
        use_reranker=body.use_reranker,
        rrf_k=body.rrf_k,
    )
    return {
        "mode": resp.mode,
        "query": resp.query,
        "results": [
            {
                "rank": item.rank,
                "score": round(item.score, 6),
                "chunk_id": item.chunk.id,
                "document_id": item.chunk.document_id,
                "collection_id": item.chunk.collection_id,
                "filename": item.chunk.filename,
                "file_type": item.chunk.metadata.get("file_type"),
                "source_location": item.chunk.source_location,
                "display_label": format_display_label(item),
                "page_number": item.chunk.page_number,
                "slide_number": item.chunk.slide_number,
                "sheet_name": item.chunk.sheet_name,
                "section_heading": item.chunk.section_heading,
                "chunk_position": item.chunk.chunk_position,
                "excerpt": make_excerpt(item.chunk.text, max_chars=320),
                "text": item.chunk.text,
                "semantic_rank": item.semantic_rank,
                "semantic_score": round(item.semantic_score, 6)
                if item.semantic_score is not None
                else None,
                "keyword_rank": item.keyword_rank,
                "keyword_score": round(item.keyword_score, 6)
                if item.keyword_score is not None
                else None,
                "rrf_score": round(item.rrf_score, 6) if item.rrf_score is not None else None,
                "rerank_score": round(item.rerank_score, 6)
                if item.rerank_score is not None
                else None,
            }
            for item in resp.results
        ],
        "diagnostics": resp.diagnostics,
    }
