from pathlib import Path
import importlib.util
import sys
import types


class _Column:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _load_streamlit_app(monkeypatch):
    streamlit = types.SimpleNamespace(
        cache_resource=lambda func: func,
        cache_data=lambda func: func,
        set_page_config=lambda **kwargs: None,
        title=lambda text: None,
        tabs=lambda labels: [_Column() for _ in labels],
        text_area=lambda *args, **kwargs: kwargs.get("value", ""),
        columns=lambda count: [_Column() for _ in range(count)],
        selectbox=lambda label, options: options[0],
        slider=lambda *args, **kwargs: kwargs.get("value"),
        button=lambda *args, **kwargs: False,
        subheader=lambda text: None,
        markdown=lambda text: None,
        code=lambda *args, **kwargs: None,
        dataframe=lambda *args, **kwargs: None,
        json=lambda value: None,
        error=lambda text: None,
        warning=lambda text: None,
        success=lambda text: None,
        expander=lambda label: _Column(),
        caption=lambda text: None,
        write=lambda text: None,
    )
    openai = types.SimpleNamespace(OpenAI=lambda **kwargs: object())
    monkeypatch.setitem(sys.modules, "streamlit", streamlit)
    monkeypatch.setitem(sys.modules, "openai", openai)

    spec = importlib.util.spec_from_file_location("streamlit_app_under_test", "ui/streamlit_app.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_split_answer_sources_splits_canonical_sources_section(monkeypatch):
    module = _load_streamlit_app(monkeypatch)

    body, sources = module.split_answer_sources("답변 본문\n\nSources\n- [문서](https://example.com)")

    assert body == "답변 본문"
    assert sources == "- [문서](https://example.com)"


def test_split_answer_sources_returns_empty_sources_when_missing(monkeypatch):
    module = _load_streamlit_app(monkeypatch)

    body, sources = module.split_answer_sources("출처 없는 답변")

    assert body == "출처 없는 답변"
    assert sources == ""


def test_source_text_preview_shortens_retrieved_metadata_text(monkeypatch):
    module = _load_streamlit_app(monkeypatch)

    preview = module.source_text_preview("사용자 요청:\n카페\n\n작업 결과 요약:\n" + "좋음 " * 80, max_chars=60)

    assert "\n" not in preview
    assert preview.endswith("...")
    assert len(preview) <= 63


def test_streamlit_app_contains_required_controls():
    app = Path('ui/streamlit_app.py')
    source = app.read_text(encoding='utf-8')

    assert 'st.set_page_config(page_title="Feedback Coding Agent RAG", layout="wide")' in source
    assert 'Feedback Coding Agent RAG' in source
    assert '간단한 할 일 관리 웹앱을 만들어줘' in source
    assert 'Compare RAG vs Vanilla' in source
    assert '저장소 보기' in source
    assert '수명주기 시연' in source
    assert 'Show Pinecone Stats' in source
    assert 'Fetch Selected Log' in source
    assert 'fetch_log_metadata(' in source
    assert 'run_comparison(' in source
    assert 'run_lifecycle_update_fetch_query(' in source
    assert 'maybe_run_delete_examples(' in source
    assert 'demo_lifecycle' in source
    assert 'st.error(str(exc))' in source
    assert 'Prompt is required.' in source
    assert 'Sources' in source
    assert 'source_text_preview(doc.text)' in source
