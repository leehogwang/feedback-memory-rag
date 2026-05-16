from feedback_rag.filters import build_metadata_filter


def test_build_metadata_filter_uses_required_pinecone_operators():
    result = build_metadata_filter(
        min_score=4,
        framework="react",
        task_kinds=["web_app", "dashboard"],
        created_after="2026-01-01",
    )

    assert result == {
        "user_score": {"$gte": 4},
        "framework": {"$eq": "react"},
        "task_kind": {"$in": ["web_app", "dashboard"]},
        "created_at": {"$gte": "2026-01-01"},
    }


def test_build_metadata_filter_omits_empty_values():
    result = build_metadata_filter(min_score=0, framework="", task_kinds=[], created_after="")

    assert result == {}
