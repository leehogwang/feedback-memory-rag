import pytest

from feedback_rag.namespace import choose_namespace


def test_choose_namespace_for_frontend_prompt():
    assert choose_namespace("간단한 할 일 관리 웹앱을 만들어줘") == "frontend"


def test_choose_namespace_for_ai_modeling_prompt():
    assert choose_namespace("PyTorch 학습 루프와 metric 분석 코드를 만들어줘") == "ai_modeling"


def test_choose_namespace_defaults_to_planning_for_unclear_prompt():
    assert choose_namespace("이 프로젝트 어떻게 하면 좋을까") == "planning"


def test_choose_namespace_rejects_ambiguous_top_match():
    with pytest.raises(ValueError, match="ambiguous.*backend.*debugging"):
        choose_namespace("API 에러 원인 분석해줘")
