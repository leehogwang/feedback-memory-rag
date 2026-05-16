import pytest

from feedback_rag.models import CodingLog, RetrievedDoc, Source


def valid_log_kwargs():
    return {
        "id": "frontend-0001",
        "namespace": "frontend",
        "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
        "result_summary": "React로 할 일 목록과 필터를 구현했다.",
        "design_choices": "차분한 색상, 8px radius, 모바일 대응",
        "feedback_reason": "사용자가 화면 구성이 명확하다고 평가했다.",
        "user_score": 5,
        "framework": "react",
        "style": "minimal-dashboard",
        "task_kind": "web_app",
        "created_at": "2026-05-16",
        "title": "frontend task #001 - todo web app",
        "url": "log://frontend/frontend-0001",
    }


def test_coding_log_builds_embedding_text_and_metadata():
    log = CodingLog(**valid_log_kwargs())

    assert "사용자 요청:" in log.embedding_text()
    assert "간단한 할 일 관리 웹앱" in log.embedding_text()
    metadata = log.metadata()
    assert metadata["text"] == log.embedding_text()
    assert metadata["title"] == "frontend task #001 - todo web app"
    assert metadata["url"] == "log://frontend/frontend-0001"
    assert metadata["user_score"] == 5
    assert metadata["created_at"] == "2026-05-16"
    assert metadata["created_at_yyyymmdd"] == 20260516


def test_coding_log_rejects_invalid_namespace():
    kwargs = valid_log_kwargs()
    kwargs["namespace"] = "science"

    with pytest.raises(ValueError, match="namespace"):
        CodingLog(**kwargs)


def test_coding_log_rejects_invalid_score():
    kwargs = valid_log_kwargs()
    kwargs["user_score"] = 6

    with pytest.raises(ValueError, match="user_score"):
        CodingLog(**kwargs)


def test_coding_log_rejects_malformed_created_at():
    kwargs = valid_log_kwargs()
    kwargs["created_at"] = "2026/05/16"

    with pytest.raises(ValueError, match="created_at"):
        CodingLog(**kwargs)


def test_coding_log_rejects_non_string_required_field():
    kwargs = valid_log_kwargs()
    kwargs["title"] = None

    with pytest.raises(ValueError, match="title"):
        CodingLog(**kwargs)


def test_source_markdown_uses_real_metadata_only():
    source = Source(title="frontend task #001", url="log://frontend/frontend-0001", score=0.91)

    assert source.to_markdown() == "- frontend task #001 (log://frontend/frontend-0001, score=0.9100)"


@pytest.mark.parametrize(
    ("title", "url"),
    [
        ("", "log://frontend/frontend-0001"),
        ("   ", "log://frontend/frontend-0001"),
        ("frontend task #001", ""),
        ("frontend task #001", "   "),
    ],
)
def test_source_rejects_blank_title_or_url(title, url):
    with pytest.raises(ValueError, match="Source"):
        Source(title=title, url=url, score=0.91)


def test_source_rejects_non_finite_score():
    with pytest.raises(ValueError, match="score"):
        Source(title="frontend task #001", url="log://frontend/frontend-0001", score=float("nan"))


def test_retrieved_doc_requires_text_title_url():
    with pytest.raises(ValueError, match="metadata"):
        RetrievedDoc(id="bad", text="", title="", url="", score=0.5)


@pytest.mark.parametrize(
    ("text", "title", "url"),
    [
        ("   ", "frontend task #001", "log://frontend/frontend-0001"),
        ("retrieved text", "   ", "log://frontend/frontend-0001"),
        ("retrieved text", "frontend task #001", "   "),
    ],
)
def test_retrieved_doc_rejects_whitespace_only_metadata(text, title, url):
    with pytest.raises(ValueError, match="metadata"):
        RetrievedDoc(id="bad", text=text, title=title, url=url, score=0.5)
