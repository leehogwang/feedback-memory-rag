from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import Any

from feedback_rag.constants import LIFECYCLE_NAMESPACE

DEMO_VECTOR_ID = "demo-lifecycle-0001"
DEMO_TEXT = "수명주기 데모용 로그"


def build_lifecycle_demo_record(embedding: Sequence[float]) -> tuple[str, dict[str, Any]]:
    metadata = {
        "text": DEMO_TEXT,
        "title": "lifecycle demo task",
        "url": "demo://lifecycle/demo-lifecycle-0001",
        "task_type": "lifecycle_demo",
        "user_score": 1,
        "framework": "pinecone",
        "style": "demo",
        "task_kind": "lifecycle",
        "created_at": "2026-05-17",
        "created_at_yyyymmdd": 20260517,
    }
    vector = {"id": DEMO_VECTOR_ID, "values": list(embedding), "metadata": metadata}
    return LIFECYCLE_NAMESPACE, vector


def run_update_example(index, embedding: Sequence[float]) -> None:
    namespace, vector = build_lifecycle_demo_record(embedding)

    # update 전에 같은 ID로 upsert해서 데모를 반복 실행해도 대상 레코드가 항상 존재하게 합니다.
    index.upsert(vectors=[vector], namespace=namespace)
    index.update(
        id=DEMO_VECTOR_ID,
        namespace=namespace,
        set_metadata={"user_score": 5, "feedback_reason": "업데이트 시연으로 5점 변경"},
    )


def run_delete_examples(index) -> None:
    # 세 삭제 방식 모두 과제 전용 네임스페이스에만 적용해 실제 RAG 데이터와 섞이지 않게 합니다.
    index.delete(ids=[DEMO_VECTOR_ID], namespace=LIFECYCLE_NAMESPACE)
    index.delete(filter={"user_score": {"$lt": 2}}, namespace=LIFECYCLE_NAMESPACE)
    index.delete(delete_all=True, namespace=LIFECYCLE_NAMESPACE)


def maybe_run_delete_examples(index, apply_deletes: bool) -> bool:
    if not apply_deletes:
        return False

    run_delete_examples(index)
    return True


def compare_fetch_query(index, query_vector: Sequence[float]) -> dict[str, Any]:
    fetch_started = perf_counter()
    fetch_result = index.fetch(ids=[DEMO_VECTOR_ID], namespace=LIFECYCLE_NAMESPACE)
    fetch_seconds = perf_counter() - fetch_started

    query_started = perf_counter()
    query_result = index.query(
        vector=list(query_vector),
        top_k=1,
        namespace=LIFECYCLE_NAMESPACE,
        include_metadata=True,
    )
    query_seconds = perf_counter() - query_started

    return {
        "fetch_seconds": fetch_seconds,
        "query_seconds": query_seconds,
        "fetch_result": fetch_result,
        "query_result": query_result,
    }


def _value_from_mapping_or_attr(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _sequence_length(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except TypeError:
        return sum(1 for _ in value)


def summarize_fetch_query(comparison: dict[str, Any]) -> dict[str, object]:
    fetch_result = comparison.get("fetch_result")
    query_result = comparison.get("query_result")
    fetch_vectors = _value_from_mapping_or_attr(fetch_result, "vectors", {})
    query_matches = _value_from_mapping_or_attr(query_result, "matches", []) or []
    top_match = query_matches[0] if query_matches else None
    usage = _value_from_mapping_or_attr(query_result, "usage")

    return {
        "fetch_seconds": comparison.get("fetch_seconds"),
        "query_seconds": comparison.get("query_seconds"),
        "fetch_returned_vectors": bool(fetch_vectors),
        "query_match_count": _sequence_length(query_matches),
        "query_top_match_id": _value_from_mapping_or_attr(top_match, "id"),
        "query_top_match_score": _value_from_mapping_or_attr(top_match, "score"),
        "query_read_units": _value_from_mapping_or_attr(usage, "read_units"),
    }
