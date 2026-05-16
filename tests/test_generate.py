import pytest

from feedback_rag.models import Source
from feedback_rag.rag.generate import append_sources, question_answering


def test_append_sources_uses_code_supplied_sources():
    answer = append_sources(
        "RAG 답변입니다.",
        [Source(title="frontend task #001", url="log://frontend/frontend-0001", score=0.95)],
    )

    assert answer.endswith("- frontend task #001 (log://frontend/frontend-0001, score=0.9500)")
    assert "Sources" in answer


def test_append_sources_rejects_empty_sources():
    with pytest.raises(ValueError, match="sources must not be empty"):
        append_sources("RAG 답변입니다.", [])


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeChatResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeChatResponse(self.content)


class FakeChat:
    def __init__(self, content):
        self.completions = FakeCompletions(content)


class FakeOpenAIClient:
    def __init__(self, content):
        self.chat = FakeChat(content)


def test_question_answering_requires_injected_openai_client():
    with pytest.raises(RuntimeError, match="openai_client is required"):
        question_answering("prompt", [Source("title", "url", 0.5)])


def test_question_answering_calls_chat_and_appends_sources():
    client = FakeOpenAIClient("본문 답변")
    sources = [Source(title="frontend task #001", url="log://frontend/frontend-0001", score=0.95)]

    answer = question_answering("프롬프트", sources, chat_model="test-chat", openai_client=client)

    assert answer.startswith("본문 답변")
    assert answer.endswith("- frontend task #001 (log://frontend/frontend-0001, score=0.9500)")
    assert client.chat.completions.calls == [
        {
            "model": "test-chat",
            "temperature": 0,
            "messages": [{"role": "user", "content": "프롬프트"}],
        }
    ]
