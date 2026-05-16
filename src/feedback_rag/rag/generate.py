from __future__ import annotations

from collections.abc import Sequence

from feedback_rag.constants import CHAT_MODEL
from feedback_rag.models import Source


def append_sources(answer: str, sources: Sequence[Source]) -> str:
    if not sources:
        raise ValueError("sources must not be empty")

    source_lines = "\n".join(source.to_markdown() for source in sources)
    return f"{answer}\n\nSources\n{source_lines}"


def question_answering(
    prompt: str,
    sources: Sequence[Source],
    chat_model: str = CHAT_MODEL,
    openai_client=None,
) -> str:
    if openai_client is None:
        raise RuntimeError("openai_client is required for question_answering")

    # 과제 기준에 맞춰 temperature=0으로 같은 근거에서는 일관된 답변이 나오게 합니다.
    response = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content or ""
    return append_sources(answer, sources)
