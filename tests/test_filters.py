import pytest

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
        "created_at_yyyymmdd": {"$gte": 20260101},
    }


def test_build_metadata_filter_omits_empty_values():
    result = build_metadata_filter(min_score=0, framework="", task_kinds=[], created_after="")

    assert result == {}


@pytest.mark.parametrize("min_score", [-1, 6])
def test_build_metadata_filter_rejects_invalid_min_score(min_score):
    with pytest.raises(ValueError, match="min_score"):
        build_metadata_filter(min_score=min_score)


def test_build_metadata_filter_strips_framework():
    result = build_metadata_filter(min_score=0, framework="  react  ")

    assert result == {"framework": {"$eq": "react"}}


def test_build_metadata_filter_rejects_whitespace_framework():
    with pytest.raises(ValueError, match="framework"):
        build_metadata_filter(min_score=0, framework="   ")


@pytest.mark.parametrize("task_kinds", [["web_app", "  "], ["web_app", 3]])
def test_build_metadata_filter_rejects_invalid_task_kind(task_kinds):
    with pytest.raises(ValueError, match="task_kinds"):
        build_metadata_filter(min_score=0, task_kinds=task_kinds)


def test_build_metadata_filter_strips_task_kinds():
    result = build_metadata_filter(min_score=0, task_kinds=[" web_app ", "dashboard"])

    assert result == {"task_kind": {"$in": ["web_app", "dashboard"]}}


@pytest.mark.parametrize("created_after", ["   ", "2026/01/01", "2026-13-01"])
def test_build_metadata_filter_rejects_invalid_created_after(created_after):
    with pytest.raises(ValueError, match="created_after"):
        build_metadata_filter(min_score=0, created_after=created_after)
