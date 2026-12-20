# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""RAG chat, streaming SSE, and conversation history routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from localmind.api.deps import AppContainer, get_container
from localmind.api.schemas import AskRequest, serialize_dataclass

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post("/ask")
async def ask_question(
    body: AskRequest,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    result = await container.generation.ask(
        question=body.question,
        conversation_id=body.conversation_id,
        collection_id=body.collection_id,
        document_ids=body.document_ids,
        mode=body.mode,
        top_k=body.top_k,
        use_reranker=body.use_reranker,
    )
    return {
        "conversation_id": result.conversation_id,
        "message_id": result.message_id,
        "answer": result.answer,
        "citations": result.citations,
        "insufficient_evidence": result.insufficient_evidence,
        "diagnostics": result.diagnostics,
    }


@router.post("/stream")
async def stream_question(
    body: AskRequest,
    container: AppContainer = Depends(get_container),
) -> StreamingResponse:
    return StreamingResponse(
        container.generation.stream_ask(
            question=body.question,
            conversation_id=body.conversation_id,
            collection_id=body.collection_id,
            document_ids=body.document_ids,
            mode=body.mode,
            top_k=body.top_k,
            use_reranker=body.use_reranker,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations")
async def list_conversations(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    items = container.repo.list_conversations()
    return {"conversations": [serialize_dataclass(c) for c in items]}


@router.get("/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    conv = container.repo.get_conversation(conversation_id)
    messages = container.repo.list_messages(conversation_id)
    return {
        "conversation": serialize_dataclass(conv),
        "messages": [serialize_dataclass(m) for m in messages],
    }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    container: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    container.repo.delete_conversation(conversation_id)
    return {"deleted_conversation_id": conversation_id}
