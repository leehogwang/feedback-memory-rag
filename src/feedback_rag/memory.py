from collections.abc import Sequence

from feedback_rag.models import RetrievedDoc
from feedback_rag.rag.retrieve import retrieve


MAX_MEMORY_TEXT_CHARS = 900


def _validate_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _truncate_memory_text(text: str) -> str:
    if len(text) <= MAX_MEMORY_TEXT_CHARS:
        return text
    return f"{text[:MAX_MEMORY_TEXT_CHARS].rstrip()}\n...[truncated]"


def format_memory_context(user_prompt: str, namespace: str, docs: Sequence[RetrievedDoc]) -> str:
    """검색된 과거 피드백 로그를 LLM 프롬프트에 넣기 좋은 문자열로 정리합니다."""
    _validate_non_empty(user_prompt, "user_prompt")
    _validate_non_empty(namespace, "namespace")

    header = [
        "[Feedback Memory Context]",
        f"Namespace: {namespace}",
        f"User request: {user_prompt.strip()}",
        (
            "아래 기억은 과거 사용자가 평가한 작업 로그입니다. "
            "실제 코딩 답변은 만들지 말고, 다음 작업 방향을 정할 때 참고하세요. "
            "현재 답변은 이 기억을 참고하되, 실제로 검색된 id/title/url/score/text만 근거로 사용하세요."
        ),
    ]

    if not docs:
        # 검색 결과가 없을 때도 호출자가 명확히 판단할 수 있도록 빈 컨텍스트를 구조화해서 반환합니다.
        return "\n".join([*header, "", "검색된 고평가 기억이 없습니다."])

    entries: list[str] = []
    for index, doc in enumerate(docs, start=1):
        # RetrievedDoc에 담긴 메타데이터만 출력해 LLM이 임의 출처를 만들 여지를 줄입니다.
        entries.append(
            "\n".join(
                [
                    f"[Memory {index}]",
                    f"id: {doc.id}",
                    f"title: {doc.title}",
                    f"url: {doc.url}",
                    f"score={doc.score:.4f}",
                    "stored feedback text:",
                    _truncate_memory_text(doc.text),
                ]
            )
        )

    return "\n\n".join(["\n".join(header), *entries])


def retrieve_memory_context(
    user_prompt: str,
    namespace: str,
    top_k: int = 5,
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> str:
    """기존 retrieve 결과의 문서만 사용해 피드백 메모리 컨텍스트를 만듭니다."""
    # 여기서는 LLM 호출을 하지 않고, 검색된 과거 피드백 문서만 프롬프트용 문자열로 바꿉니다.
    docs, _sources = retrieve(
        user_prompt,
        top_k,
        namespace,
        min_score=min_score,
        framework=framework,
        task_kinds=task_kinds,
        created_after=created_after,
    )
    return format_memory_context(user_prompt=user_prompt, namespace=namespace, docs=docs)
