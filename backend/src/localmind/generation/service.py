# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""End-to-end RAG answer generation and citation validation service."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from localmind.citations.validator import validate_and_bind_citations
from localmind.core.config import Settings
from localmind.database.repositories import Repository
from localmind.generation.base import ChatMessage, LLMProvider
from localmind.generation.context_builder import build_rag_context
from localmind.generation.mock_provider import MockLLMProvider, NoneLLMProvider
from localmind.generation.ollama_provider import OllamaProvider
from localmind.retrieval.hybrid import RetrievalService, RetrievedPassage, SearchMode

_INSUFFICIENT_RESPONSE = (
    "The indexed documents do not contain enough evidence to answer this question."
)
_REFUSAL_HINT_RE = re.compile(
    r"(?i)(do not contain enough evidence|insufficient (information|evidence)|not mentioned in the (provided|indexed) (documents|sources|context))"
)
_QUERY_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_QUERY_STOPWORDS = frozenset(
    {
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "did",
        "are",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "about",
        "explain",
        "tell",
        "summarize",
        "according",
        "document",
        "documents",
    }
)


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate configured local LLM provider."""
    name = settings.llm_provider.lower().strip()
    if name == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model_name=settings.ollama_model,
        )
    if name == "mock":
        return MockLLMProvider()
    if name == "none":
        return NoneLLMProvider()
    return OllamaProvider(
        base_url=settings.ollama_base_url,
        model_name=settings.ollama_model,
    )


@dataclass(slots=True)
class AskResult:
    """Complete grounded answer result persisted and returned by API."""

    conversation_id: str
    message_id: str
    answer: str
    citations: list[dict[str, Any]]
    insufficient_evidence: bool
    diagnostics: dict[str, Any] = field(default_factory=dict)


class GenerationService:
    """Executes RAG pipeline: retrieve -> fuse -> rerank -> context -> generate -> verify citations."""

    def __init__(
        self,
        *,
        settings: Settings,
        repo: Repository,
        retrieval: RetrievalService,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.retrieval = retrieval
        self.provider: LLMProvider = provider or build_llm_provider(settings)

    def reconfigure(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = build_llm_provider(settings)

    def _has_sufficient_evidence(self, question: str, passages: list[RetrievedPassage]) -> bool:
        if not passages:
            return False
        q_terms = {
            t for t in _QUERY_TOKEN_RE.findall(question.lower()) if t not in _QUERY_STOPWORDS
        }
        if not q_terms:
            return True

        # Check either keyword match or strong semantic similarity on top passages
        top = passages[:3]
        max_sem = max((p.semantic_score or 0.0) for p in top)
        any_keyword_hit = any(p.keyword_rank is not None for p in top)
        lexical_overlap = any(
            bool(q_terms & set(_QUERY_TOKEN_RE.findall(p.chunk.text.lower()))) for p in top
        )
        return any_keyword_hit or lexical_overlap or max_sem >= 0.42

    def _prepare_conversation(
        self,
        *,
        question: str,
        conversation_id: str | None,
        collection_id: str | None,
    ) -> tuple[str, list[ChatMessage]]:
        if conversation_id:
            conv = self.repo.get_conversation(conversation_id)
            prior = self.repo.list_messages(conv.id)
            history = [ChatMessage(role=m.role, content=m.content) for m in prior]
            return conv.id, history

        new_id = str(uuid.uuid4())
        title = question.strip()[:72] or "New Conversation"
        self.repo.create_conversation(new_id, title=title, collection_id=collection_id)
        return new_id, []

    async def ask(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> AskResult:
        conv_id, history = self._prepare_conversation(
            question=question,
            conversation_id=conversation_id,
            collection_id=collection_id,
        )
        self.repo.add_message(
            message_id=str(uuid.uuid4()),
            conversation_id=conv_id,
            role="user",
            content=question.strip(),
        )

        search_resp = self.retrieval.search(
            question,
            mode=mode,
            top_k=top_k or self.settings.final_top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            use_reranker=use_reranker,
        )
        sufficient = self._has_sufficient_evidence(question, search_resp.results)
        ctx = build_rag_context(
            question=question,
            passages=search_resp.results if sufficient else [],
            history=history,
            max_context_chars=self.settings.max_context_chars,
        )

        if not sufficient or not ctx.context_map:
            raw_answer = _INSUFFICIENT_RESPONSE
            insufficient_flag = True
        else:
            raw_answer = await self.provider.generate(
                ctx.messages,
                temperature=self.settings.llm_temperature,
                timeout=self.settings.llm_timeout_seconds,
            )
            insufficient_flag = bool(_REFUSAL_HINT_RE.search(raw_answer))

        report = validate_and_bind_citations(
            raw_answer,
            ctx.context_map,
            insufficient_evidence=insufficient_flag,
        )

        # If model answered affirmatively with sources available but forgot citations,
        # attach top retrieved verified source only when strictly factual? No — never fabricate
        # inline claims; keep report.citations strictly bound to validated markers.
        citations_dicts = [c.to_dict() for c in report.citations]
        diagnostics: dict[str, Any] = {
            "provider": self.provider.provider_name,
            "model": self.provider.model_name,
            "retrieval": search_resp.diagnostics,
            "retrieved_count": len(search_resp.results),
            "context_chars": ctx.total_context_chars,
            "redundant_passages_removed": ctx.dropped_redundant,
            "injection_warnings": ctx.injection_warnings,
            "dropped_invalid_citations": report.dropped_invalid_refs,
            "insufficient_evidence": insufficient_flag,
        }

        msg_id = str(uuid.uuid4())
        self.repo.add_message(
            message_id=msg_id,
            conversation_id=conv_id,
            role="assistant",
            content=report.answer_text,
            citations=citations_dicts,
            diagnostics=diagnostics,
        )

        return AskResult(
            conversation_id=conv_id,
            message_id=msg_id,
            answer=report.answer_text,
            citations=citations_dicts,
            insufficient_evidence=insufficient_flag,
            diagnostics=diagnostics,
        )

    async def stream_ask(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        collection_id: str | None = None,
        document_ids: list[str] | None = None,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> AsyncIterator[str]:
        """Yield Server-Sent Events (SSE) frames for streaming chat responses."""
        conv_id, history = self._prepare_conversation(
            question=question,
            conversation_id=conversation_id,
            collection_id=collection_id,
        )
        self.repo.add_message(
            message_id=str(uuid.uuid4()),
            conversation_id=conv_id,
            role="user",
            content=question.strip(),
        )

        search_resp = self.retrieval.search(
            question,
            mode=mode,
            top_k=top_k or self.settings.final_top_k,
            collection_id=collection_id,
            document_ids=document_ids,
            use_reranker=use_reranker,
        )
        sufficient = self._has_sufficient_evidence(question, search_resp.results)
        ctx = build_rag_context(
            question=question,
            passages=search_resp.results if sufficient else [],
            history=history,
            max_context_chars=self.settings.max_context_chars,
        )

        yield _sse_event("meta", {"conversation_id": conv_id, "retrieval": search_resp.diagnostics})

        chunks_collected: list[str] = []
        if not sufficient or not ctx.context_map:
            insufficient_flag = True
            chunks_collected.append(_INSUFFICIENT_RESPONSE)
            yield _sse_event("token", {"token": _INSUFFICIENT_RESPONSE})
        else:
            async for token in self.provider.stream_generate(
                ctx.messages,
                temperature=self.settings.llm_temperature,
                timeout=self.settings.llm_timeout_seconds,
            ):
                chunks_collected.append(token)
                yield _sse_event("token", {"token": token})
            raw_joined = "".join(chunks_collected)
            insufficient_flag = bool(_REFUSAL_HINT_RE.search(raw_joined))

        raw_answer = "".join(chunks_collected)
        report = validate_and_bind_citations(
            raw_answer,
            ctx.context_map,
            insufficient_evidence=insufficient_flag,
        )
        citations_dicts = [c.to_dict() for c in report.citations]
        diagnostics: dict[str, Any] = {
            "provider": self.provider.provider_name,
            "model": self.provider.model_name,
            "retrieval": search_resp.diagnostics,
            "retrieved_count": len(search_resp.results),
            "context_chars": ctx.total_context_chars,
            "redundant_passages_removed": ctx.dropped_redundant,
            "injection_warnings": ctx.injection_warnings,
            "dropped_invalid_citations": report.dropped_invalid_refs,
            "insufficient_evidence": insufficient_flag,
        }

        msg_id = str(uuid.uuid4())
        self.repo.add_message(
            message_id=msg_id,
            conversation_id=conv_id,
            role="assistant",
            content=report.answer_text,
            citations=citations_dicts,
            diagnostics=diagnostics,
        )

        yield _sse_event(
            "done",
            {
                "conversation_id": conv_id,
                "message_id": msg_id,
                "answer": report.answer_text,
                "citations": citations_dicts,
                "insufficient_evidence": insufficient_flag,
                "diagnostics": diagnostics,
            },
        )


def _sse_event(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"
