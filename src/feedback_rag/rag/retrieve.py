from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from feedback_rag.config import load_settings
from feedback_rag.embeddings import embed_texts
from feedback_rag.filters import build_metadata_filter
from feedback_rag.models import RetrievedDoc, Source
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index


def _matches_from_query_response(response: Any) -> Sequence[Any]:
    if hasattr(response, "matches"):
        return response.matches
    return response["matches"]


def docs_and_sources_from_matches(matches: Sequence[Any]) -> tuple[list[RetrievedDoc], list[Source]]:
    docs: list[RetrievedDoc] = []
    sources: list[Source] = []

    for match in matches:
        metadata = getattr(match, "metadata", {}) or {}
        score = float(match.score)
        # Pinecone에는 text/title/url 메타데이터를 저장해 두고, citation은 이 값에서만 만듭니다.
        doc = RetrievedDoc(
            id=str(match.id),
            text=metadata.get("text"),
            title=metadata.get("title"),
            url=metadata.get("url"),
            score=score,
        )
        docs.append(doc)
        sources.append(doc.source())

    return docs, sources


def _lazy_openai_client(settings):
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key)


def _lazy_pinecone_index(settings):
    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    return get_index(pinecone_client, settings)


def retrieve(
    query: str,
    top_k: int,
    namespace: str,
    openai_client=None,
    pinecone_index=None,
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> tuple[list[RetrievedDoc], list[Source]]:
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0: {top_k}")

    settings = None
    if openai_client is None or pinecone_index is None:
        settings = load_settings()
    if openai_client is None:
        openai_client = _lazy_openai_client(settings)
    if pinecone_index is None:
        pinecone_index = _lazy_pinecone_index(settings)

    # retrieve 단계는 쿼리 임베딩, Pinecone 검색, 문서/출처 분리까지만 책임집니다.
    query_embedding = embed_texts(openai_client, [query])[0]
    metadata_filter = build_metadata_filter(
        min_score=min_score,
        framework=framework,
        task_kinds=task_kinds,
        created_after=created_after,
    )
    response = pinecone_index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        filter=metadata_filter,
    )
    return docs_and_sources_from_matches(_matches_from_query_response(response))
