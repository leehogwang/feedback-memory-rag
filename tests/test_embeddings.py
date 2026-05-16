import pytest

from feedback_rag.embeddings import embed_logs_with_cache, embed_texts, load_embedding_cache
from feedback_rag.models import CodingLog


class FakeEmbeddingItem:
    def __init__(self, embedding):
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self, embeddings=None):
        if embeddings is None:
            embeddings = [[0.1, 0.2], [0.3, 0.4]]
        self.data = [FakeEmbeddingItem(embedding) for embedding in embeddings]


class FakeEmbeddings:
    def __init__(self, responses=None):
        self.create_calls = 0
        self.inputs = []
        self.responses = list(responses or [])

    def create(self, model, input):
        self.create_calls += 1
        assert model == "text-embedding-3-small"
        self.inputs.append(list(input))
        if self.responses:
            return FakeEmbeddingResponse(self.responses.pop(0))
        return FakeEmbeddingResponse()


class FakeClient:
    def __init__(self, responses=None):
        self.embeddings = FakeEmbeddings(responses=responses)


def test_embed_texts_returns_embeddings_in_order():
    assert embed_texts(FakeClient(), ["alpha", "beta"]) == [[0.1, 0.2], [0.3, 0.4]]


def test_embed_texts_returns_empty_without_api_call():
    client = FakeClient()

    assert embed_texts(client, []) == []
    assert client.embeddings.create_calls == 0


def test_embed_texts_batches_requests_and_preserves_order():
    client = FakeClient(responses=[[[0.1], [0.2]], [[0.3], [0.4]], [[0.5]]])

    embeddings = embed_texts(client, ["a", "b", "c", "d", "e"], batch_size=2)

    assert embeddings == [[0.1], [0.2], [0.3], [0.4], [0.5]]
    assert client.embeddings.inputs == [["a", "b"], ["c", "d"], ["e"]]


def test_embed_texts_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size must be at least 1"):
        embed_texts(FakeClient(), ["alpha"], batch_size=0)


def test_embed_texts_rejects_mismatched_response_length():
    client = FakeClient(responses=[[[0.1]]])

    with pytest.raises(ValueError, match="embedding response length"):
        embed_texts(client, ["alpha", "beta"], batch_size=2)


def make_log(log_id="frontend-0001", prompt="웹앱", result_summary="프론트 구현"):
    return CodingLog(
        id=log_id,
        namespace="frontend",
        prompt=prompt,
        result_summary=result_summary,
        design_choices="모바일",
        feedback_reason="좋음",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url=f"log://frontend/{log_id}",
    )


def test_embed_logs_with_cache_reuses_unchanged_embeddings(tmp_path):
    cache_path = tmp_path / "embeddings_cache.json"
    log = make_log()
    first_client = FakeClient(responses=[[[0.1, 0.2]]])

    first_embeddings = embed_logs_with_cache(first_client, [log], cache_path, expected_dimension=2)

    assert first_embeddings == [[0.1, 0.2]]
    assert first_client.embeddings.create_calls == 1

    second_client = FakeClient(responses=[[[9.9, 9.9]]])
    second_embeddings = embed_logs_with_cache(second_client, [log], cache_path, expected_dimension=2)

    assert second_embeddings == [[0.1, 0.2]]
    assert second_client.embeddings.create_calls == 0


def test_embed_logs_with_cache_reembeds_changed_text(tmp_path):
    cache_path = tmp_path / "embeddings_cache.json"
    original_log = make_log(result_summary="프론트 구현")
    changed_log = make_log(result_summary="프론트 구현 후 접근성 개선")

    embed_logs_with_cache(FakeClient(responses=[[[0.1, 0.2]]]), [original_log], cache_path, expected_dimension=2)
    changed_client = FakeClient(responses=[[[0.3, 0.4]]])

    embeddings = embed_logs_with_cache(changed_client, [changed_log], cache_path, expected_dimension=2)

    assert embeddings == [[0.3, 0.4]]
    assert changed_client.embeddings.create_calls == 1


def test_load_embedding_cache_rejects_malformed_cache(tmp_path):
    cache_path = tmp_path / "embeddings_cache.json"
    cache_path.write_text('{"bad": {"embedding": [0.1, 0.2]}}', encoding="utf-8")

    with pytest.raises(ValueError, match="embedding must be a list"):
        load_embedding_cache(cache_path, expected_dimension=2)


def test_load_embedding_cache_rejects_inconsistent_dimension(tmp_path):
    cache_path = tmp_path / "embeddings_cache.json"
    cache_path.write_text('{"bad": [0.1, 0.2, 0.3]}', encoding="utf-8")

    with pytest.raises(ValueError, match="expected dimension 2"):
        load_embedding_cache(cache_path, expected_dimension=2)
