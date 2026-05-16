from datetime import datetime
from typing import Any


def _date_to_yyyymmdd(value: str, field_name: str) -> int:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank")
    try:
        parsed = datetime.strptime(stripped, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format: {value}") from exc
    return int(parsed.strftime("%Y%m%d"))


def build_metadata_filter(
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> dict[str, Any]:
    """Pinecone query에 넘길 메타데이터 필터를 구성합니다."""
    metadata_filter: dict[str, Any] = {}

    if min_score < 0 or min_score > 5:
        raise ValueError(f"min_score must be between 0 and 5: {min_score}")

    # 사용자가 준 최소 평점이 있을 때만 점수 하한 조건을 검색에 적용합니다.
    if min_score > 0:
        metadata_filter["user_score"] = {"$gte": min_score}

    # 프레임워크는 정확히 같은 값만 찾도록 Pinecone의 동등 비교 연산자를 씁니다.
    if framework:
        stripped_framework = framework.strip()
        if not stripped_framework:
            raise ValueError("framework must not be blank")
        metadata_filter["framework"] = {"$eq": stripped_framework}

    # 여러 작업 유형 중 하나에 해당하는 피드백을 찾기 위해 포함 연산자를 씁니다.
    if task_kinds:
        stripped_task_kinds: list[str] = []
        for task_kind in task_kinds:
            if not isinstance(task_kind, str) or not task_kind.strip():
                raise ValueError("task_kinds must contain non-empty strings")
            stripped_task_kinds.append(task_kind.strip())
        metadata_filter["task_kind"] = {"$in": stripped_task_kinds}

    # Pinecone 범위 비교는 숫자 필드에 걸어야 하므로 날짜를 YYYYMMDD 정수로 바꿉니다.
    if created_after:
        metadata_filter["created_at_yyyymmdd"] = {"$gte": _date_to_yyyymmdd(created_after, "created_after")}

    return metadata_filter
