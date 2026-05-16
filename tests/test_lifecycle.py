from feedback_rag.lifecycle import (
    build_lifecycle_demo_record,
    compare_fetch_query,
    run_delete_examples,
    run_update_example,
)


class FakeIndex:
    def __init__(self):
        self.calls = []

    def delete(self, **kwargs):
        self.calls.append(("delete", kwargs))


class FullFakeIndex(FakeIndex):
    def upsert(self, **kwargs):
        self.calls.append(("upsert", kwargs))

    def update(self, **kwargs):
        self.calls.append(("update", kwargs))

    def fetch(self, **kwargs):
        self.calls.append(("fetch", kwargs))
        return {"vectors": {"demo-lifecycle-0001": {"id": "demo-lifecycle-0001"}}}

    def query(self, **kwargs):
        self.calls.append(("query", kwargs))
        return {"matches": [{"id": "demo-lifecycle-0001", "score": 1.0}]}


def test_build_lifecycle_demo_record_uses_demo_namespace():
    namespace, vector = build_lifecycle_demo_record([0.1, 0.2, 0.3])

    assert namespace == "demo_lifecycle"
    assert vector["id"] == "demo-lifecycle-0001"
    assert vector["values"] == [0.1, 0.2, 0.3]
    assert vector["metadata"]["title"] == "lifecycle demo task"
    assert vector["metadata"]["created_at_yyyymmdd"] == 20260517


def test_run_update_example_upserts_then_updates_demo_record():
    index = FullFakeIndex()

    run_update_example(index, [0.1, 0.2, 0.3])

    assert index.calls[0][0] == "upsert"
    assert index.calls[0][1]["namespace"] == "demo_lifecycle"
    assert index.calls[0][1]["vectors"][0]["id"] == "demo-lifecycle-0001"
    assert (
        "update",
        {
            "id": "demo-lifecycle-0001",
            "namespace": "demo_lifecycle",
            "set_metadata": {"user_score": 5, "feedback_reason": "업데이트 시연으로 5점 변경"},
        },
    ) in index.calls


def test_run_delete_examples_uses_three_delete_modes():
    index = FakeIndex()

    run_delete_examples(index)

    assert ("delete", {"ids": ["demo-lifecycle-0001"], "namespace": "demo_lifecycle"}) in index.calls
    assert ("delete", {"filter": {"user_score": {"$lt": 2}}, "namespace": "demo_lifecycle"}) in index.calls
    assert ("delete", {"delete_all": True, "namespace": "demo_lifecycle"}) in index.calls


def test_compare_fetch_query_returns_timings_and_results():
    index = FullFakeIndex()

    result = compare_fetch_query(index, [0.1, 0.2, 0.3])

    assert ("fetch", {"ids": ["demo-lifecycle-0001"], "namespace": "demo_lifecycle"}) in index.calls
    assert (
        "query",
        {
            "vector": [0.1, 0.2, 0.3],
            "top_k": 1,
            "namespace": "demo_lifecycle",
            "include_metadata": True,
        },
    ) in index.calls
    assert result["fetch_seconds"] >= 0
    assert result["query_seconds"] >= 0
    assert result["fetch_result"]["vectors"]["demo-lifecycle-0001"]["id"] == "demo-lifecycle-0001"
    assert result["query_result"]["matches"][0]["id"] == "demo-lifecycle-0001"
