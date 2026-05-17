from types import SimpleNamespace

import pytest

from feedback_rag.models import CodingLog
from feedback_rag.repository_view import (
    describe_index_summary,
    fetch_log_metadata,
    namespace_counts,
    preview_logs,
)


def _log(id_: str, namespace: str, score: int = 5) -> CodingLog:
    return CodingLog(
        id=id_,
        namespace=namespace,
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        result_summary="컴포넌트 상태를 분리했다.",
        design_choices="모바일 우선 레이아웃",
        feedback_reason="사용자가 결과를 좋아했다.",
        user_score=score,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-17",
        title=f"{namespace} feedback log",
        url=f"log://{namespace}/{id_}",
    )


def test_namespace_counts_keeps_assignment_namespace_order():
    logs = [_log("backend-0001", "backend"), _log("frontend-0001", "frontend")]

    rows = namespace_counts(logs)

    assert rows[0] == {"namespace": "frontend", "local_logs": 1}
    assert rows[1] == {"namespace": "backend", "local_logs": 1}
    assert rows[-1] == {"namespace": "ai_modeling", "local_logs": 0}


def test_preview_logs_returns_table_ready_rows_for_selected_namespace():
    logs = [_log("frontend-0001", "frontend"), _log("frontend-0002", "frontend", score=4)]

    rows = preview_logs(logs, namespace="frontend", limit=1)

    assert rows == [
        {
            "id": "frontend-0001",
            "title": "frontend feedback log",
            "user_score": 5,
            "framework": "react",
            "task_kind": "web_app",
            "url": "log://frontend/frontend-0001",
            "text_preview": "사용자 요청:\n간단한 할 일 관리 웹앱을 만들어줘\n\n작업 결과 요약:\n컴포넌트 상태를 분리했다.",
        }
    ]


def test_describe_index_summary_normalizes_stats_response():
    stats = SimpleNamespace(
        dimension=1536,
        metric="cosine",
        total_vector_count=300,
        namespaces={"frontend": SimpleNamespace(vector_count=60)},
    )

    summary, namespace_rows = describe_index_summary(stats)

    assert summary == {"dimension": 1536, "metric": "cosine", "total_vector_count": 300, "namespace_count": 1}
    assert namespace_rows == [{"namespace": "frontend", "pinecone_vectors": 60}]


class FakeIndex:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def fetch(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_fetch_log_metadata_reads_pinecone_metadata_by_id():
    response = SimpleNamespace(
        vectors={
            "frontend-0001": SimpleNamespace(
                metadata={
                    "text": "사용자 요청:\n간단한 할 일 관리 웹앱",
                    "title": "frontend feedback log",
                    "url": "log://frontend/frontend-0001",
                    "user_score": 5,
                    "framework": "react",
                    "task_kind": "web_app",
                    "created_at": "2026-05-17",
                }
            )
        }
    )
    index = FakeIndex(response)

    metadata = fetch_log_metadata(index, namespace="frontend", log_id="frontend-0001")

    assert index.calls == [{"ids": ["frontend-0001"], "namespace": "frontend"}]
    assert metadata["title"] == "frontend feedback log"
    assert metadata["url"] == "log://frontend/frontend-0001"
    assert metadata["text"].startswith("사용자 요청:")


def test_fetch_log_metadata_fails_when_required_citation_fields_are_missing():
    response = SimpleNamespace(vectors={"frontend-0001": SimpleNamespace(metadata={"title": "missing url"})})

    with pytest.raises(ValueError, match="metadata must include text, title, and url"):
        fetch_log_metadata(FakeIndex(response), namespace="frontend", log_id="frontend-0001")
