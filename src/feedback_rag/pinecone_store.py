from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from feedback_rag.constants import BATCH_SIZE, EMBEDDING_DIMENSION, INDEX_METRIC
from feedback_rag.dataset import batch_items
from feedback_rag.models import CodingLog

Vector = dict[str, Any]
ServerlessSpec = None


def create_pinecone_client(settings):
    from pinecone import Pinecone

    return Pinecone(api_key=settings.pinecone_api_key)


def _index_names(client) -> set[str]:
    names = client.list_indexes()
    if hasattr(names, "names"):
        return set(names.names())
    return {getattr(index, "name", index["name"] if isinstance(index, dict) else str(index)) for index in names}


def ensure_index(client, settings) -> None:
    if settings.pinecone_index_name in _index_names(client):
        return

    global ServerlessSpec
    if ServerlessSpec is None:
        # 테스트에서는 이 이름을 fake로 바꾸고, 실제 실행에서는 Pinecone SDK를 여기서 로드합니다.
        from pinecone import ServerlessSpec as PineconeServerlessSpec

        ServerlessSpec = PineconeServerlessSpec

    client.create_index(
        name=settings.pinecone_index_name,
        dimension=EMBEDDING_DIMENSION,
        metric=INDEX_METRIC,
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


def get_index(client, settings):
    return client.Index(settings.pinecone_index_name)


def build_vectors(logs: Sequence[CodingLog], embeddings: Sequence[Sequence[float]]) -> list[Vector]:
    if len(logs) != len(embeddings):
        raise ValueError("logs and embeddings must have the same length")

    vectors: list[Vector] = []
    for log, embedding in zip(logs, embeddings, strict=True):
        # log.id는 생성 단계에서 고정된 ID라 재실행해도 같은 레코드를 upsert합니다.
        vectors.append({"id": log.id, "values": list(embedding), "metadata": log.metadata()})
    return vectors


def group_vectors_by_namespace(
    logs: Sequence[CodingLog], embeddings: Sequence[Sequence[float]]
) -> dict[str, list[Vector]]:
    if len(logs) != len(embeddings):
        raise ValueError("logs and embeddings must have the same length")

    grouped: dict[str, list[Vector]] = defaultdict(list)
    for log, vector in zip(logs, build_vectors(logs, embeddings), strict=True):
        grouped[log.namespace].append(vector)
    return dict(grouped)


def upsert_grouped_vectors(index, grouped_vectors: Mapping[str, Sequence[Vector]]) -> int:
    total = 0
    for namespace, vectors in grouped_vectors.items():
        for batch in batch_items(list(vectors), BATCH_SIZE):
            index.upsert(vectors=batch, namespace=namespace)
            total += len(batch)
    return total
