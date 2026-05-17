from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from feedback_rag.constants import NAMESPACES
from feedback_rag.models import CodingLog


def _value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def namespace_counts(logs: Sequence[CodingLog]) -> list[dict[str, int | str]]:
    counts = Counter(log.namespace for log in logs)
    return [{"namespace": namespace, "local_logs": counts.get(namespace, 0)} for namespace in NAMESPACES]


def preview_logs(logs: Sequence[CodingLog], namespace: str, limit: int = 10) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for log in logs:
        if log.namespace != namespace:
            continue
        metadata = log.metadata()
        preview = metadata["text"].split("\n\n구현 선택:", maxsplit=1)[0]
        rows.append(
            {
                "id": log.id,
                "title": log.title,
                "user_score": log.user_score,
                "framework": log.framework,
                "task_kind": log.task_kind,
                "url": log.url,
                "text_preview": preview,
            }
        )
        if len(rows) >= limit:
            break
    return rows


def describe_index_summary(stats: Any) -> tuple[dict[str, object], list[dict[str, object]]]:
    # Pinecone SDK 응답은 객체/딕셔너리 형태가 섞일 수 있어 UI 표시에 맞게 한 번 정규화합니다.
    namespaces = _value(stats, "namespaces", {}) or {}
    namespace_rows = [
        {"namespace": namespace, "pinecone_vectors": _value(value, "vector_count", 0)}
        for namespace, value in sorted(namespaces.items())
    ]
    summary = {
        "dimension": _value(stats, "dimension"),
        "metric": _value(stats, "metric"),
        "total_vector_count": _value(stats, "total_vector_count"),
        "namespace_count": len(namespace_rows),
    }
    return summary, namespace_rows


def fetch_log_metadata(index: Any, namespace: str, log_id: str) -> dict[str, Any]:
    # fetch는 의미 검색이 아니라 "이 ID가 실제 Pinecone에 저장됐는지"를 보여주는 데모용 직접 조회입니다.
    result = index.fetch(ids=[log_id], namespace=namespace)
    vectors = _value(result, "vectors", {}) or {}
    vector = vectors.get(log_id)
    if vector is None:
        raise ValueError(f"Pinecone vector not found: {namespace}/{log_id}")
    metadata = dict(_value(vector, "metadata", {}) or {})
    required = ("text", "title", "url")
    if any(not metadata.get(field) for field in required):
        raise ValueError("Pinecone metadata must include text, title, and url")
    return metadata
