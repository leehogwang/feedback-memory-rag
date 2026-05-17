from feedback_rag.memory import format_memory_context
from feedback_rag.models import RetrievedDoc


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
