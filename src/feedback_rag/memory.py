from collections.abc import Sequence
from datetime import date
from uuid import uuid4

from feedback_rag.config import load_settings
from feedback_rag.embeddings import embed_texts
from feedback_rag.models import RetrievedDoc
from feedback_rag.models import CodingLog
from feedback_rag.namespace import choose_namespace
from feedback_rag.pinecone_store import build_vectors, create_pinecone_client, ensure_index, get_index
from feedback_rag.rag.retrieve import retrieve


MAX_MEMORY_TEXT_CHARS = 900


def _validate_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _truncate_memory_text(text: str) -> str:
    if len(text) <= MAX_MEMORY_TEXT_CHARS:
        return text
    return f"{text[:MAX_MEMORY_TEXT_CHARS].rstrip()}\n...[truncated]"


def _default_log_id(namespace: str) -> str:
    return f"{namespace}-{date.today().isoformat()}-{uuid4().hex[:8]}"


def build_feedback_log(
    user_prompt: str,
    result_summary: str,
    user_score: int,
    namespace: str | None = None,
    feedback_reason: str = "사용자가 작업 후 점수로 평가했다.",
    design_choices: str = "코딩 에이전트가 작업 중 선택한 구현 방향을 저장했다.",
    framework: str = "general",
    style: str = "concise",
    task_kind: str = "general",
    log_id: str | None = None,
    created_at: str | None = None,
) -> CodingLog:
    """사용자 피드백을 Pinecone에 저장할 CodingLog로 변환합니다."""
    selected_namespace = namespace or choose_namespace(user_prompt)
    selected_log_id = log_id or _default_log_id(selected_namespace)
    selected_created_at = created_at or date.today().isoformat()

    # 점수와 메타데이터 필수값 검증은 CodingLog의 __post_init__에서 한 번에 처리합니다.
    return CodingLog(
        id=selected_log_id,
        namespace=selected_namespace,
        prompt=user_prompt,
        result_summary=result_summary,
        design_choices=design_choices,
        feedback_reason=feedback_reason,
        user_score=user_score,
        framework=framework,
        style=style,
        task_kind=task_kind,
        created_at=selected_created_at,
        title=f"{selected_namespace} feedback memory {selected_log_id}",
        url=f"memory://{selected_namespace}/{selected_log_id}",
    )


def _create_openai_client(settings):
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key)


def remember_feedback(
    user_prompt: str,
    result_summary: str,
    user_score: int,
    namespace: str | None = None,
    feedback_reason: str = "사용자가 작업 후 점수로 평가했다.",
    design_choices: str = "코딩 에이전트가 작업 중 선택한 구현 방향을 저장했다.",
    framework: str = "general",
    style: str = "concise",
    task_kind: str = "general",
    openai_client=None,
    pinecone_index=None,
    log_id: str | None = None,
    created_at: str | None = None,
) -> CodingLog:
    """피드백 로그 하나를 임베딩한 뒤 해당 네임스페이스에 단건 upsert합니다."""
    log = build_feedback_log(
        user_prompt=user_prompt,
        result_summary=result_summary,
        user_score=user_score,
        namespace=namespace,
        feedback_reason=feedback_reason,
        design_choices=design_choices,
        framework=framework,
        style=style,
        task_kind=task_kind,
        log_id=log_id,
        created_at=created_at,
    )

    settings = None
    if openai_client is None or pinecone_index is None:
        settings = load_settings()
    if openai_client is None:
        openai_client = _create_openai_client(settings)
    if pinecone_index is None:
        pinecone_client = create_pinecone_client(settings)
        ensure_index(pinecone_client, settings)
        pinecone_index = get_index(pinecone_client, settings)

    # 단일 로그만 저장하므로 embed_texts 입력도 1개, upsert 벡터도 정확히 1개로 유지합니다.
    embedding = embed_texts(openai_client, [log.embedding_text()])[0]
    vector = build_vectors([log], [embedding])
    pinecone_index.upsert(vectors=vector, namespace=log.namespace)
    return log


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
