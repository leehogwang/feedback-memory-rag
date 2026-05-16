from __future__ import annotations

import re
from collections.abc import Sequence

from feedback_rag.constants import CHAT_MODEL
from feedback_rag.models import Source

_MODEL_SOURCE_HEADING = re.compile(r"(?im)^\s{0,3}#{0,6}\s*(sources|references|citations|출처)\s*:?\s*$")


def strip_model_sources(answer: str) -> str:
    # 모델이 만든 출처 섹션은 모두 버리고, 코드가 검증한 Source 목록만 남깁니다.
    match = _MODEL_SOURCE_HEADING.search(answer)
    if match is None:
        return answer.strip()
    return answer[: match.start()].rstrip()


def append_sources(answer: str, sources: Sequence[Source]) -> str:
    if not sources:
        raise ValueError("sources must not be empty")

    sanitized_answer = strip_model_sources(answer)
    source_lines = "\n".join(source.to_markdown() for source in sources)
    return f"{sanitized_answer}\n\nSources\n{source_lines}"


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
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the user prompt context. Sources are appended by code. "
                    "Do not include a Sources, References, Citations, or 출처 section."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content or ""
    return append_sources(answer, sources)
