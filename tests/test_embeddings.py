from feedback_rag.embeddings import embed_texts


class FakeEmbeddingItem:
    def __init__(self, embedding):
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self):
        self.data = [FakeEmbeddingItem([0.1, 0.2]), FakeEmbeddingItem([0.3, 0.4])]


class FakeEmbeddings:
    def create(self, model, input):
        assert model == "text-embedding-3-small"
        assert input == ["alpha", "beta"]
        return FakeEmbeddingResponse()


class FakeClient:
    embeddings = FakeEmbeddings()


def test_embed_texts_returns_embeddings_in_order():
    assert embed_texts(FakeClient(), ["alpha", "beta"]) == [[0.1, 0.2], [0.3, 0.4]]
