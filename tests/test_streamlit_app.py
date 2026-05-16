from pathlib import Path


def test_streamlit_app_contains_required_controls():
    app = Path('ui/streamlit_app.py')
    source = app.read_text(encoding='utf-8')

    assert 'st.set_page_config(page_title="Feedback Coding Agent RAG", layout="wide")' in source
    assert 'Feedback Coding Agent RAG' in source
    assert '간단한 할 일 관리 웹앱을 만들어줘' in source
    assert 'Compare RAG vs Vanilla' in source
    assert 'run_comparison(' in source
    assert 'st.error(str(exc))' in source
