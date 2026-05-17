from feedback_rag.memory import build_feedback_log, format_memory_context, remember_feedback
from feedback_rag.models import RetrievedDoc
import feedback_rag.memory as memory


def test_format_memory_context_includes_only_retrieved_metadata():
    docs = [
        RetrievedDoc(
            id="frontend-0001",
            text=(
                "사용자 요청:\n간단한 할 일 관리 웹앱을 만들어줘\n\n"
                "작업 결과 요약:\n컴포넌트 상태를 분리했다.\n\n"
                "구현 선택:\n모바일 우선 레이아웃\n\n"
                "사용자 평가:\n점수: 5\n이유: 사용자가 구조를 좋아했다."
            ),
            title="frontend feedback log #001",
            url="log://frontend/frontend-0001",
            score=0.91,
        )
    ]

    context = format_memory_context(
        user_prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        docs=docs,
    )

    assert "[Feedback Memory Context]" in context
    assert "Namespace: frontend" in context
    assert "User request: 간단한 할 일 관리 웹앱을 만들어줘" in context
    assert "frontend-0001" in context
    assert "frontend feedback log #001" in context
    assert "score=0.9100" in context
    assert "사용자가 구조를 좋아했다." in context
    assert "아래 기억은 과거 사용자가 평가한 작업 로그" in context
    assert "실제 코딩 답변은 만들지 말고, 다음 작업 방향을 정할 때 참고하세요." in context


def test_format_memory_context_returns_clear_empty_context():
    context = format_memory_context(
        user_prompt="새로운 작업",
        namespace="debugging",
        docs=[],
    )

    assert "[Feedback Memory Context]" in context
    assert "검색된 고평가 기억이 없습니다." in context
    assert "Namespace: debugging" in context
    assert "User request: 새로운 작업" in context


class FakeDoc:
    def __init__(self, id_, title):
        self.id = id_
        self.title = title
        self.url = f"log://frontend/{id_}"
        self.text = "사용자 평가:\n점수: 5\n이유: 좋은 구조"
        self.score = 0.88


def test_retrieve_memory_context_uses_existing_retrieve_and_formats(monkeypatch):
    calls = []

    def fake_retrieve(query, top_k, namespace, min_score=4, **kwargs):
        calls.append(
            {
                "query": query,
                "top_k": top_k,
                "namespace": namespace,
                "min_score": min_score,
                "kwargs": kwargs,
            }
        )
        return [FakeDoc("frontend-0001", "frontend feedback log #001")], []

    monkeypatch.setattr(memory, "retrieve", fake_retrieve)

    context = memory.retrieve_memory_context(
        user_prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        top_k=3,
        min_score=5,
        framework="react",
    )

    assert calls == [
        {
            "query": "간단한 할 일 관리 웹앱을 만들어줘",
            "top_k": 3,
            "namespace": "frontend",
            "min_score": 5,
            "kwargs": {"framework": "react", "task_kinds": None, "created_after": ""},
        }
    ]
    assert "frontend-0001" in context
    assert "gpt-4.1-mini" not in context


def test_retrieve_memory_context_defaults_to_top_k_5(monkeypatch):
    calls = []

    def fake_retrieve(query, top_k, namespace, min_score=4, **kwargs):
        calls.append(
            {
                "query": query,
                "top_k": top_k,
                "namespace": namespace,
                "min_score": min_score,
                "kwargs": kwargs,
            }
        )
        return [FakeDoc("frontend-0002", "frontend feedback log #002")], []

    monkeypatch.setattr(memory, "retrieve", fake_retrieve)

    context = memory.retrieve_memory_context(
        user_prompt="대시보드 화면을 개선해줘",
        namespace="frontend",
    )

    assert calls == [
        {
            "query": "대시보드 화면을 개선해줘",
            "top_k": 5,
            "namespace": "frontend",
            "min_score": 4,
            "kwargs": {"framework": "", "task_kinds": None, "created_after": ""},
        }
    ]
    assert "frontend-0002" in context


def test_build_feedback_log_validates_score_and_generates_metadata():
    log = build_feedback_log(
        user_prompt="사용자 CRUD API를 만들어줘",
        result_summary="FastAPI 라우터와 서비스 계층을 분리했다.",
        user_score=5,
        namespace="backend",
        feedback_reason="구조가 명확해서 좋았다.",
        design_choices="라우터는 얇게 두고 비즈니스 로직은 서비스에 배치했다.",
        framework="fastapi",
        task_kind="crud_api",
        log_id="backend-manual-0001",
        created_at="2026-05-17",
    )

    assert log.id == "backend-manual-0001"
    assert log.namespace == "backend"
    assert log.user_score == 5
    assert log.metadata()["title"] == "backend feedback memory backend-manual-0001"
    assert log.metadata()["url"] == "memory://backend/backend-manual-0001"


def test_build_feedback_log_uses_namespace_router_when_namespace_is_none():
    log = build_feedback_log(
        user_prompt="pytest traceback 실패 원인을 분석해줘",
        result_summary="traceback 기준으로 실패 지점을 찾았다.",
        user_score=4,
        namespace=None,
        feedback_reason="원인 설명이 정확했다.",
        design_choices="재현 로그를 먼저 확인했다.",
        framework="pytest",
        task_kind="debugging",
        log_id="debugging-manual-0002",
        created_at="2026-05-17",
    )

    assert log.namespace == "debugging"
    assert log.metadata()["url"] == "memory://debugging/debugging-manual-0002"


def test_build_feedback_log_rejects_invalid_score_through_coding_log():
    try:
        build_feedback_log(
            user_prompt="사용자 CRUD API를 만들어줘",
            result_summary="FastAPI 라우터와 서비스 계층을 분리했다.",
            user_score=6,
            namespace="backend",
            feedback_reason="구조가 명확해서 좋았다.",
            design_choices="라우터는 얇게 두었다.",
            framework="fastapi",
            task_kind="crud_api",
            log_id="backend-manual-0002",
            created_at="2026-05-17",
        )
    except ValueError as exc:
        assert "user_score must be between 1 and 5" in str(exc)
    else:
        raise AssertionError("expected invalid user_score to raise ValueError")


class FakeEmbeddings:
    def __init__(self):
        self.create_calls = []

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        return type("Response", (), {"data": [type("Item", (), {"embedding": [0.1, 0.2, 0.3]})()]})()


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeIndex:
    def __init__(self):
        self.upsert_calls = []

    def upsert(self, vectors, namespace):
        self.upsert_calls.append({"vectors": vectors, "namespace": namespace})


def test_remember_feedback_embeds_and_upserts_single_memory():
    index = FakeIndex()
    openai_client = FakeOpenAIClient()

    log = remember_feedback(
        user_prompt="pytest 실패 원인을 분석해줘",
        result_summary="실패 재현 명령과 traceback 기준으로 원인을 좁혔다.",
        user_score=4,
        namespace="debugging",
        feedback_reason="진단이 정확했다.",
        design_choices="먼저 재현하고 로그를 확인했다.",
        framework="pytest",
        task_kind="debugging",
        openai_client=openai_client,
        pinecone_index=index,
        log_id="debugging-manual-0001",
        created_at="2026-05-17",
    )

    assert log.id == "debugging-manual-0001"
    assert len(openai_client.embeddings.create_calls) == 1
    assert openai_client.embeddings.create_calls[0]["input"] == [log.embedding_text()]
    assert "pytest 실패 원인을 분석해줘" in openai_client.embeddings.create_calls[0]["input"][0]
    assert "실패 재현 명령과 traceback 기준으로 원인을 좁혔다." in openai_client.embeddings.create_calls[0]["input"][0]
    assert "점수: 4" in openai_client.embeddings.create_calls[0]["input"][0]
    assert len(index.upsert_calls) == 1
    assert index.upsert_calls[0]["namespace"] == "debugging"
    vector = index.upsert_calls[0]["vectors"][0]
    assert vector["id"] == "debugging-manual-0001"
    assert vector["values"] == [0.1, 0.2, 0.3]
    assert vector["metadata"]["user_score"] == 4
    assert vector["metadata"]["text"] == log.embedding_text()
    assert vector["metadata"]["title"] == "debugging feedback memory debugging-manual-0001"
    assert vector["metadata"]["url"] == "memory://debugging/debugging-manual-0001"
    assert vector["metadata"]["created_at_yyyymmdd"] == 20260517
