from feedback_rag.models import CodingLog
from feedback_rag.pinecone_store import build_vectors, group_vectors_by_namespace


def test_build_vectors_uses_stable_id_values_metadata():
    log = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        result_summary="React 앱을 구현했다.",
        design_choices="모바일 대응",
        feedback_reason="좋은 구성",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )

    vectors = build_vectors([log], [[0.1, 0.2, 0.3]])

    assert vectors[0]["id"] == "frontend-0001"
    assert vectors[0]["values"] == [0.1, 0.2, 0.3]
    assert vectors[0]["metadata"]["title"] == "frontend task #001"
    assert vectors[0]["metadata"]["text"].startswith("사용자 요청:")


def test_group_vectors_by_namespace_keeps_records_separate():
    log_a = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="웹앱",
        result_summary="프론트 구현",
        design_choices="모바일",
        feedback_reason="좋음",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )
    log_b = CodingLog(
        id="backend-0001",
        namespace="backend",
        prompt="API",
        result_summary="API 구현",
        design_choices="계층 분리",
        feedback_reason="좋음",
        user_score=4,
        framework="fastapi",
        style="layered-api",
        task_kind="crud_api",
        created_at="2026-05-16",
        title="backend task #001",
        url="log://backend/backend-0001",
    )

    grouped = group_vectors_by_namespace([log_a, log_b], [[0.1], [0.2]])

    assert set(grouped) == {"frontend", "backend"}
    assert grouped["frontend"][0]["id"] == "frontend-0001"
    assert grouped["backend"][0]["id"] == "backend-0001"
