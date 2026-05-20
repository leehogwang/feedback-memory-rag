from __future__ import annotations

from dataclasses import dataclass

from feedback_rag.constants import CHAT_MODEL
from feedback_rag.models import RetrievedDoc
from feedback_rag.rag.generate import question_answering
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import retrieve


@dataclass(frozen=True)
class ComparisonResult:
    prompt: str
    namespace: str
    rag_answer: str
    vanilla_answer: str
    retrieved_docs: tuple[RetrievedDoc, ...] = ()


def vanilla_answer(prompt: str, openai_client, chat_model: str = CHAT_MODEL) -> str:
    # Vanilla 경로는 검색 컨텍스트와 코드 출처 첨부 없이 같은 질문만 직접 모델에 보냅니다.
    response = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": "Answer the user directly without retrieved context or a Sources section.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return (response.choices[0].message.content or "").strip()


def run_comparison(
    prompt: str,
    namespace: str,
    top_k: int,
    openai_client,
    pinecone_index,
    chat_model: str,
    min_score: int = 4,
) -> ComparisonResult:
    # RAG 경로는 검색된 문서로 프롬프트를 만든 뒤, question_answering이 검증된 출처를 붙입니다.
    docs, sources = retrieve(
        prompt,
        top_k,
        namespace,
        openai_client=openai_client,
        pinecone_index=pinecone_index,
        min_score=min_score,
    )
    rag_prompt = prompt_with_context_builder(prompt, docs)
    rag_response = question_answering(
        rag_prompt,
        sources,
        chat_model=chat_model,
        openai_client=openai_client,
    )
    vanilla_response = vanilla_answer(prompt, openai_client, chat_model)

    return ComparisonResult(
        prompt=prompt,
        namespace=namespace,
        rag_answer=rag_response,
        vanilla_answer=vanilla_response,
        retrieved_docs=tuple(docs),
    )


def format_comparison_markdown(result: ComparisonResult) -> str:
    return (
        "## Prompt\n"
        f"{result.prompt}\n\n"
        "## Namespace\n"
        f"{result.namespace}\n\n"
        "## RAG Answer\n"
        f"{result.rag_answer}\n\n"
        "## Vanilla Answer\n"
        f"{result.vanilla_answer}\n"
    )
