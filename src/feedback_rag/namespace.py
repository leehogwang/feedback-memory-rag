from feedback_rag.constants import NAMESPACES


KEYWORDS_BY_NAMESPACE = {
    "frontend": ("웹", "화면", "ui", "react", "페이지", "대시보드", "할 일"),
    "backend": ("api", "서버", "db", "database", "fastapi", "인증", "crud"),
    "debugging": ("오류", "에러", "traceback", "실패", "디버깅", "안돼", "왜"),
    "planning": ("계획", "설계", "prd", "문서", "어떻게", "구조"),
    "ai_modeling": ("pytorch", "학습", "모델", "metric", "전처리", "딥러닝", "머신러닝"),
}


def choose_namespace(prompt: str) -> str:
    """명시적 네임스페이스가 없을 때 프롬프트 키워드로 검색 영역을 고릅니다."""
    lowered_prompt = prompt.lower()
    scores: dict[str, int] = {}

    for namespace in NAMESPACES:
        keywords = KEYWORDS_BY_NAMESPACE[namespace]
        # 네임스페이스별 키워드가 프롬프트에 몇 개 들어있는지 세어 가장 가까운 영역을 고릅니다.
        scores[namespace] = sum(1 for keyword in keywords if keyword in lowered_prompt)

    if all(score == 0 for score in scores.values()):
        return "planning"

    return max(NAMESPACES, key=lambda namespace: scores[namespace])
