from dataclasses import dataclass

import feedback_rag.pinecone_store as pinecone_store
from feedback_rag.models import CodingLog
from feedback_rag.pinecone_store import (
    build_vectors,
    ensure_index,
    get_index,
    group_vectors_by_namespace,
    upsert_grouped_vectors,
)


@dataclass(frozen=True)
class FakeSettings:
    pinecone_index_name: str = "feedback-rag"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"


class FakeIndexList:
    def __init__(self, names):
        self._names = names

    def names(self):
        return self._names


class FakePineconeClient:
    def __init__(self, existing_names=()):
        self.existing_names = list(existing_names)
        self.create_index_calls = []
        self.index_calls = []
        self.index = object()

    def list_indexes(self):
        return FakeIndexList(self.existing_names)

    def create_index(self, **kwargs):
        self.create_index_calls.append(kwargs)

    def Index(self, name):
        self.index_calls.append(name)
        return self.index


class FakeServerlessSpec:
    def __init__(self, cloud, region):
        self.cloud = cloud
        self.region = region


class FakeIndex:
    def __init__(self):
        self.upsert_calls = []

    def upsert(self, vectors, namespace):
        self.upsert_calls.append({"vectors": vectors, "namespace": namespace})


def test_build_vectors_uses_stable_id_values_metadata():
    log = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        result_summary="React 앱을 구현했다.",
        design_choices="모바일 대응",
        feedback_reason="좋은 구성",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )

    vectors = build_vectors([log], [[0.1, 0.2, 0.3]])

    assert vectors[0]["id"] == "frontend-0001"
    assert vectors[0]["values"] == [0.1, 0.2, 0.3]
    assert vectors[0]["metadata"]["title"] == "frontend task #001"
    assert vectors[0]["metadata"]["text"].startswith("사용자 요청:")


def test_group_vectors_by_namespace_keeps_records_separate():
    log_a = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="웹앱",
        result_summary="프론트 구현",
        design_choices="모바일",
        feedback_reason="좋음",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )
    log_b = CodingLog(
        id="backend-0001",
        namespace="backend",
        prompt="API",
        result_summary="API 구현",
        design_choices="계층 분리",
        feedback_reason="좋음",
        user_score=4,
        framework="fastapi",
        style="layered-api",
        task_kind="crud_api",
        created_at="2026-05-16",
        title="backend task #001",
        url="log://backend/backend-0001",
    )

    grouped = group_vectors_by_namespace([log_a, log_b], [[0.1], [0.2]])

    assert set(grouped) == {"frontend", "backend"}
    assert grouped["frontend"][0]["id"] == "frontend-0001"
    assert grouped["backend"][0]["id"] == "backend-0001"


def test_ensure_index_skips_create_when_index_exists():
    client = FakePineconeClient(existing_names=["feedback-rag"])

    ensure_index(client, FakeSettings())

    assert client.create_index_calls == []


def test_ensure_index_creates_missing_index_with_assignment_settings(monkeypatch):
    monkeypatch.setattr(pinecone_store, "ServerlessSpec", FakeServerlessSpec)
    client = FakePineconeClient(existing_names=[])

    ensure_index(client, FakeSettings())

    assert len(client.create_index_calls) == 1
    call = client.create_index_calls[0]
    assert call["name"] == "feedback-rag"
    assert call["dimension"] == 1536
    assert call["metric"] == "cosine"
    assert isinstance(call["spec"], FakeServerlessSpec)
    assert call["spec"].cloud == "aws"
    assert call["spec"].region == "us-east-1"


def test_get_index_returns_named_pinecone_index():
    client = FakePineconeClient()

    index = get_index(client, FakeSettings())

    assert index is client.index
    assert client.index_calls == ["feedback-rag"]


def test_upsert_grouped_vectors_batches_by_100_and_uses_namespaces():
    index = FakeIndex()
    grouped_vectors = {
        "frontend": [{"id": f"frontend-{number}", "values": [0.1], "metadata": {}} for number in range(205)],
        "backend": [{"id": "backend-1", "values": [0.2], "metadata": {}}],
    }

    total = upsert_grouped_vectors(index, grouped_vectors)

    assert total == 206
    assert [call["namespace"] for call in index.upsert_calls] == ["frontend", "frontend", "frontend", "backend"]
    assert [len(call["vectors"]) for call in index.upsert_calls] == [100, 100, 5, 1]
