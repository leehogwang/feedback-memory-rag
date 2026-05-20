from feedback_rag.compare import ComparisonResult, format_comparison_markdown, run_comparison, vanilla_answer
from feedback_rag.models import RetrievedDoc, Source


def test_format_comparison_markdown_contains_both_paths_and_sources():
    result = ComparisonResult(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        rag_answer="RAG 답변\n\nSources\n- frontend task #001 (log://frontend/frontend-0001, score=0.9500)",
        vanilla_answer="Vanilla 답변",
    )

    markdown = format_comparison_markdown(result)

    assert "## Prompt" in markdown
    assert "## RAG Answer" in markdown
    assert "## Vanilla Answer" in markdown
    assert "log://frontend/frontend-0001" in markdown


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
    def __init__(self, content="Vanilla 답변"):
        self.chat = FakeChat(content)


def test_vanilla_answer_uses_temperature_zero_and_requested_model():
    client = FakeOpenAIClient()

    answer = vanilla_answer("질문", client, "test-chat")

    assert answer == "Vanilla 답변"
    assert client.chat.completions.calls == [
        {
            "model": "test-chat",
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer the user directly without retrieved context or a Sources section.",
                },
                {"role": "user", "content": "질문"},
            ],
        }
    ]


def test_run_comparison_uses_retrieve_prompt_rag_and_vanilla_paths(monkeypatch):
    calls = []
    docs = [RetrievedDoc("frontend-0001", "이전 구현 로그", "frontend task #001", "log://frontend/frontend-0001", 0.95)]
    sources = [Source("frontend task #001", "log://frontend/frontend-0001", 0.95)]

    def fake_retrieve(query, top_k, namespace, openai_client, pinecone_index, min_score):
        calls.append(("retrieve", query, top_k, namespace, openai_client, pinecone_index, min_score))
        return docs, sources

    def fake_prompt_builder(query, retrieved_docs):
        calls.append(("prompt", query, retrieved_docs))
        return "RAG 프롬프트"

    def fake_question_answering(prompt, answer_sources, chat_model, openai_client):
        calls.append(("question_answering", prompt, answer_sources, chat_model, openai_client))
        return "RAG 답변"

    def fake_vanilla_answer(prompt, openai_client, chat_model):
        calls.append(("vanilla_answer", prompt, openai_client, chat_model))
        return "Vanilla 답변"

    monkeypatch.setattr("feedback_rag.compare.retrieve", fake_retrieve)
    monkeypatch.setattr("feedback_rag.compare.prompt_with_context_builder", fake_prompt_builder)
    monkeypatch.setattr("feedback_rag.compare.question_answering", fake_question_answering)
    monkeypatch.setattr("feedback_rag.compare.vanilla_answer", fake_vanilla_answer)

    openai_client = object()
    pinecone_index = object()
    result = run_comparison(
        "간단한 할 일 관리 웹앱을 만들어줘",
        "frontend",
        5,
        openai_client,
        pinecone_index,
        "test-chat",
        min_score=4,
    )

    assert result == ComparisonResult(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        rag_answer="RAG 답변",
        vanilla_answer="Vanilla 답변",
        retrieved_docs=tuple(docs),
    )
    assert calls == [
        ("retrieve", "간단한 할 일 관리 웹앱을 만들어줘", 5, "frontend", openai_client, pinecone_index, 4),
        ("prompt", "간단한 할 일 관리 웹앱을 만들어줘", docs),
        ("question_answering", "RAG 프롬프트", sources, "test-chat", openai_client),
        ("vanilla_answer", "간단한 할 일 관리 웹앱을 만들어줘", openai_client, "test-chat"),
    ]
