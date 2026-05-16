from typing import Any


def build_metadata_filter(
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> dict[str, Any]:
    """Pinecone query에 넘길 메타데이터 필터를 구성합니다."""
    metadata_filter: dict[str, Any] = {}

    # 사용자가 준 최소 평점이 있을 때만 점수 하한 조건을 검색에 적용합니다.
    if min_score > 0:
        metadata_filter["user_score"] = {"$gte": min_score}

    # 프레임워크는 정확히 같은 값만 찾도록 Pinecone의 동등 비교 연산자를 씁니다.
    if framework:
        metadata_filter["framework"] = {"$eq": framework}

    # 여러 작업 유형 중 하나에 해당하는 피드백을 찾기 위해 포함 연산자를 씁니다.
    if task_kinds:
        metadata_filter["task_kind"] = {"$in": task_kinds}

    # 특정 날짜 이후에 생성된 피드백만 검색할 때 문자열 날짜 기준 하한을 둡니다.
    if created_after:
        metadata_filter["created_at"] = {"$gte": created_after}

    return metadata_filter
