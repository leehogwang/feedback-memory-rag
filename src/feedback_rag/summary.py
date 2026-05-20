from __future__ import annotations

from feedback_rag.constants import CHAT_MODEL

MAX_SUMMARY_CHARS = 1200


def summarize_feedback_result(
    user_prompt: str,
    result_text: str,
    chat_model: str = CHAT_MODEL,
    openai_client=None,
) -> str:
    """코딩 작업 결과 텍스트를 피드백 메모리에 저장할 짧은 요약으로 바꿉니다."""
    if openai_client is None:
        raise RuntimeError("openai_client is required for summarize_feedback_result")
    if not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string")
    if not result_text.strip():
        raise ValueError("result_text must be a non-empty string")

    # 사용자가 쓰는 요약이 아니라, LLM이 저장용으로만 간결한 한국어 요약을 생성합니다.
    response = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You write concise Korean memory summaries for coding-agent feedback. "
                    "Summarize what was delivered so a future coding agent can reproduce the user's preferred result "
                    "for a similar request. Include the implemented features, core logic, data flow, important technical "
                    "decisions, and visible UI/design choices when present. Return one plain Korean sentence only. "
                    "Do not mention the score. Do not invent details that are not in the result text."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"사용자 요청:\n{user_prompt.strip()}\n\n"
                    f"에이전트 작업 결과:\n{result_text.strip()}\n\n"
                    "나중에 비슷한 요청에서 재사용할 수 있도록 구현 기능, 핵심 로직, 기술 선택, UI/디자인 특징을 "
                    "한국어 한 문장으로 요약하세요."
                ),
            },
        ],
    )
    summary = (response.choices[0].message.content or "").strip()
    if not summary:
        raise ValueError("summary model returned an empty response")
    return summary[:MAX_SUMMARY_CHARS]
