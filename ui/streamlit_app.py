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
from feedback_rag.dataset import load_logs_jsonl
from feedback_rag.pinecone_store import create_pinecone_client, get_index
from feedback_rag.repository_view import (
    describe_index_summary,
    fetch_log_metadata,
    namespace_counts,
    preview_logs,
)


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


@st.cache_data
def local_logs():
    # 저장소 보기 탭은 Pinecone 전체 스캔 대신 적재 원본 JSONL을 빠르게 읽어 시연 목록으로 사용합니다.
    return load_logs_jsonl(REPO_ROOT / "data" / "raw" / "coding_logs.jsonl")


st.set_page_config(page_title="Feedback Coding Agent RAG", layout="wide")

st.title("Feedback Coding Agent RAG")

repository_tab, compare_tab = st.tabs(["저장소 보기", "답변 비교"])

with repository_tab:
    st.subheader("Stored feedback logs")
    logs = local_logs()
    st.dataframe(namespace_counts(logs), use_container_width=True)

    repository_left, repository_right = st.columns(2)
    with repository_left:
        repository_namespace = st.selectbox("Repository namespace", NAMESPACES)
        st.dataframe(preview_logs(logs, repository_namespace, limit=10), use_container_width=True)

    with repository_right:
        namespace_logs = [log for log in logs if log.namespace == repository_namespace]
        selected_log_id = st.selectbox("Fetch ID from Pinecone", [log.id for log in namespace_logs])
        if st.button("Show Pinecone Stats"):
            try:
                _, pinecone_index = clients()
                summary, namespace_rows = describe_index_summary(pinecone_index.describe_index_stats())
                st.markdown("#### Pinecone index stats")
                st.json(summary)
                st.dataframe(namespace_rows, use_container_width=True)
            except Exception as exc:
                st.error(str(exc))

        if st.button("Fetch Selected Log"):
            try:
                _, pinecone_index = clients()
                metadata = fetch_log_metadata(
                    pinecone_index,
                    namespace=repository_namespace,
                    log_id=selected_log_id,
                )
                st.markdown("#### Pinecone fetch metadata")
                st.json(
                    {
                        "id": selected_log_id,
                        "namespace": repository_namespace,
                        "title": metadata.get("title"),
                        "url": metadata.get("url"),
                        "user_score": metadata.get("user_score"),
                        "framework": metadata.get("framework"),
                        "task_kind": metadata.get("task_kind"),
                        "created_at": metadata.get("created_at"),
                    }
                )
                st.text_area("Stored text", value=metadata["text"], height=260)
            except Exception as exc:
                st.error(str(exc))

with compare_tab:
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
