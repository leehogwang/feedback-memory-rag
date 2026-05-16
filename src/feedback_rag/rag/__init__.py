"""Modular RAG pipeline helpers."""

from feedback_rag.rag.generate import append_sources, question_answering, strip_model_sources
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import docs_and_sources_from_matches, retrieve

__all__ = [
    "append_sources",
    "docs_and_sources_from_matches",
    "prompt_with_context_builder",
    "question_answering",
    "retrieve",
    "strip_model_sources",
]
