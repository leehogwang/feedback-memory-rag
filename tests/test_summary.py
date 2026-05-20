import pytest

from feedback_rag.summary import summarize_feedback_result


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeChatCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("Response", (), {"choices": [FakeChoice(self.content)]})()


class FakeChat:
    def __init__(self, content):
        self.completions = FakeChatCompletions(content)


class FakeOpenAIClient:
    def __init__(self, content):
        self.chat = FakeChat(content)


def test_summarize_feedback_result_calls_llm_for_korean_memory_summary():
    client = FakeOpenAIClient("어두운 커피 hero와 고급 메뉴 섹션을 갖춘 카페 광고 페이지를 구현했다.")

    summary = summarize_feedback_result("카페 광고 페이지 만들어줘", "index.html과 styles.css를 만들었다.", openai_client=client)

    assert summary == "어두운 커피 hero와 고급 메뉴 섹션을 갖춘 카페 광고 페이지를 구현했다."
    assert client.chat.completions.calls[0]["model"] == "gpt-4.1-mini"
    assert client.chat.completions.calls[0]["temperature"] == 0
    assert "카페 광고 페이지 만들어줘" in client.chat.completions.calls[0]["messages"][1]["content"]
    assert "index.html과 styles.css를 만들었다." in client.chat.completions.calls[0]["messages"][1]["content"]


def test_summarize_feedback_result_prompt_captures_logic_features_and_design():
    client = FakeOpenAIClient("CRUD 로직과 반응형 UI를 함께 구현했다.")

    summarize_feedback_result("관리자 대시보드 만들어줘", "필터링 로직과 카드형 UI를 구현했다.", openai_client=client)

    system_prompt = client.chat.completions.calls[0]["messages"][0]["content"]
    user_prompt = client.chat.completions.calls[0]["messages"][1]["content"]
    assert "implemented features" in system_prompt
    assert "core logic" in system_prompt
    assert "data flow" in system_prompt
    assert "important technical decisions" in system_prompt
    assert "visible UI/design choices" in system_prompt
    assert "Do not invent details" in system_prompt
    assert "구현 기능, 핵심 로직, 기술 선택, UI/디자인 특징" in user_prompt


def test_summarize_feedback_result_requires_injected_client():
    with pytest.raises(RuntimeError, match="openai_client is required"):
        summarize_feedback_result("작업 요청", "작업 결과")


def test_summarize_feedback_result_rejects_empty_result():
    with pytest.raises(ValueError, match="result_text must be a non-empty string"):
        summarize_feedback_result("작업 요청", " ", openai_client=FakeOpenAIClient("요약"))
