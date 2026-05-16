import pytest

from feedback_rag.rag.retrieve import docs_and_sources_from_matches, retrieve


class FakeMatch:
    def __init__(self):
        self.id = "frontend-0001"
        self.score = 0.95
        self.metadata = {
            "text": "사용자 요청:\n간단한 할 일 관리 웹앱",
            "title": "frontend task #001",
            "url": "log://frontend/frontend-0001",
        }


def test_docs_and_sources_from_matches_extracts_real_metadata():
    docs, sources = docs_and_sources_from_matches([FakeMatch()])

    assert docs[0].id == "frontend-0001"
    assert docs[0].text.startswith("사용자 요청")
    assert sources[0].title == "frontend task #001"
    assert sources[0].url == "log://frontend/frontend-0001"


def test_retrieve_rejects_non_positive_top_k():
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        retrieve("질문", 0, "frontend", openai_client=object(), pinecone_index=object())


class FakeEmbedding:
    def __init__(self, embedding):
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self, embedding):
        self.data = [FakeEmbedding(embedding)]


class FakeEmbeddings:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeEmbeddingResponse([0.1, 0.2, 0.3])


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeQueryResponse:
    def __init__(self, matches):
        self.matches = matches


class FakeIndex:
    def __init__(self):
        self.query_kwargs = None

    def query(self, **kwargs):
        self.query_kwargs = kwargs
        return FakeQueryResponse([FakeMatch()])


def test_retrieve_sends_filter_namespace_and_metadata_to_index():
    openai_client = FakeOpenAIClient()
    index = FakeIndex()

    docs, sources = retrieve(
        "간단한 할 일 관리 웹앱",
        3,
        "frontend",
        openai_client=openai_client,
        pinecone_index=index,
        min_score=4,
        framework="react",
        task_kinds=["web_app"],
        created_after="2026-01-01",
    )

    assert docs[0].id == "frontend-0001"
    assert sources[0].title == "frontend task #001"
    assert index.query_kwargs == {
        "vector": [0.1, 0.2, 0.3],
        "top_k": 3,
        "namespace": "frontend",
        "include_metadata": True,
        "filter": {
            "user_score": {"$gte": 4},
            "framework": {"$eq": "react"},
            "task_kind": {"$in": ["web_app"]},
            "created_at_yyyymmdd": {"$gte": 20260101},
        },
    }
