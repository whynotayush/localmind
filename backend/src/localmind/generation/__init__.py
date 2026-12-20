# Copyright (c) 2026 whynotayush — All Rights Reserved. See LICENSE.

"""Local LLM generation and RAG orchestration package."""

from localmind.generation.base import ChatMessage, LLMModelInfo, LLMProvider
from localmind.generation.context_builder import SYSTEM_PROMPT, BuiltContext, build_rag_context
from localmind.generation.mock_provider import MockLLMProvider, NoneLLMProvider
from localmind.generation.ollama_provider import OllamaProvider
from localmind.generation.service import AskResult, GenerationService, build_llm_provider

__all__ = [
    "SYSTEM_PROMPT",
    "AskResult",
    "BuiltContext",
    "ChatMessage",
    "GenerationService",
    "LLMModelInfo",
    "LLMProvider",
    "MockLLMProvider",
    "NoneLLMProvider",
    "OllamaProvider",
    "build_llm_provider",
    "build_rag_context",
]
