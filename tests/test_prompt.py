import pytest

from feedback_rag.models import RetrievedDoc
from feedback_rag.rag.prompt import prompt_with_context_builder


def test_prompt_builder_includes_query_context_and_grounding_rule():
    docs = [
        RetrievedDoc(
            id="frontend-0001",
            text="사용자 요청:\n간단한 할 일 관리 웹앱\n\n구현 선택:\n상태 필터와 모바일 대응",
            title="frontend task #001",
            url="log://frontend/frontend-0001",
            score=0.95,
        )
    ]

    prompt = prompt_with_context_builder("간단한 할 일 관리 웹앱을 만들어줘", docs)

    assert "검색된 과거 작업 로그" in prompt
    assert "간단한 할 일 관리 웹앱을 만들어줘" in prompt
    assert "상태 필터와 모바일 대응" in prompt
    assert "근거에 없는 과거 사례를 만들지 마세요" in prompt


def test_prompt_builder_rejects_no_docs():
    with pytest.raises(RuntimeError, match="No retrieved documents"):
        prompt_with_context_builder("질문", [])
