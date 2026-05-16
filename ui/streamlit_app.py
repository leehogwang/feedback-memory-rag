from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st
from openai import OpenAI

from feedback_rag.compare import run_comparison
from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL, NAMESPACES
from feedback_rag.pinecone_store import create_pinecone_client, get_index


@st.cache_resource
def clients():
    # API 클라이언트는 Streamlit 재실행마다 새로 만들지 않도록 한 번만 캐시합니다.
    settings = load_settings()
    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    pinecone_index = get_index(pinecone_client, settings)
    return openai_client, pinecone_index


def split_answer_sources(answer: str) -> tuple[str, str]:
    # question_answering이 붙이는 표준 Sources 구간만 분리해 본문과 출처를 따로 보여줍니다.
    body, separator, sources = answer.partition("\n\nSources\n")
    if not separator:
        return answer, ""
    return body, sources


st.set_page_config(page_title="Feedback Coding Agent RAG", layout="wide")

st.title("Feedback Coding Agent RAG")

prompt = st.text_area(
    "Prompt",
    value="간단한 할 일 관리 웹앱을 만들어줘",
    height=140,
)

control_left, control_middle, control_right = st.columns(3)
with control_left:
    namespace = st.selectbox("Namespace", NAMESPACES)
with control_middle:
    top_k = st.slider("Top K", min_value=1, max_value=10, value=5)
with control_right:
    min_score = st.slider("Minimum user_score", min_value=1, max_value=5, value=4)

if st.button("Compare RAG vs Vanilla", type="primary"):
    if not prompt.strip():
        st.error("Prompt is required.")
    else:
        try:
            openai_client, pinecone_index = clients()
            result = run_comparison(
                prompt=prompt,
                namespace=namespace,
                top_k=top_k,
                openai_client=openai_client,
                pinecone_index=pinecone_index,
                chat_model=CHAT_MODEL,
                min_score=min_score,
            )
            rag_answer, rag_sources = split_answer_sources(result.rag_answer)

            rag_column, vanilla_column = st.columns(2)
            with rag_column:
                st.subheader("RAG")
                st.markdown(rag_answer)
                if rag_sources:
                    st.markdown("#### Sources")
                    st.markdown(rag_sources)
            with vanilla_column:
                st.subheader("Vanilla")
                st.markdown(result.vanilla_answer)
        except Exception as exc:
            st.error(str(exc))
