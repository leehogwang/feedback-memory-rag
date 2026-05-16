from __future__ import annotations

from feedback_rag.constants import NAMESPACES
from feedback_rag.models import CodingLog


_NAMESPACE_BLUEPRINTS = {
    "frontend": {
        "frameworks": ("react", "vue", "svelte"),
        "styles": ("minimal-dashboard", "mobile-first", "accessible-ui"),
        "task_kind": "web_app",
        "prompts": (
            "할 일 관리 웹앱에서 완료 상태와 필터를 구현해줘",
            "반응형 대시보드 화면과 빈 상태 UI를 만들어줘",
            "상품 목록 카드와 검색 입력을 접근성 있게 구성해줘",
        ),
        "results": (
            "컴포넌트 상태를 분리하고 목록 렌더링과 필터 동작을 구현했다.",
            "레이아웃 그리드와 반응형 브레이크포인트를 정리했다.",
            "입력 폼, 버튼 상태, 빈 결과 메시지를 함께 구성했다.",
        ),
        "choices": (
            "모바일 화면에서 먼저 읽히도록 단일 컬럼을 기본으로 두고 데스크톱에서 확장했다.",
            "8px radius와 명확한 포커스 링으로 반복 사용 화면의 가독성을 높였다.",
            "색상 대비와 키보드 탐색 순서를 우선해 접근성을 보강했다.",
        ),
    },
    "backend": {
        "frameworks": ("fastapi", "django", "flask"),
        "styles": ("service-layer", "rest-api", "transactional"),
        "task_kind": "api",
        "prompts": (
            "사용자 피드백 저장 API와 조회 API를 만들어줘",
            "작업 로그 검색 엔드포인트에 페이지네이션을 추가해줘",
            "관리자용 상태 변경 API에 검증 로직을 넣어줘",
        ),
        "results": (
            "요청 스키마와 응답 스키마를 분리하고 CRUD 흐름을 연결했다.",
            "커서 기반 조회와 총 개수 응답을 추가했다.",
            "서비스 계층에서 권한과 상태 전이를 검증하도록 구현했다.",
        ),
        "choices": (
            "라우터는 얇게 두고 비즈니스 규칙은 서비스 함수로 모았다.",
            "중복 호출에도 같은 결과가 나오도록 안정적인 식별자를 사용했다.",
            "검증 실패는 명확한 4xx 오류로 빠르게 드러나게 했다.",
        ),
    },
    "debugging": {
        "frameworks": ("pytest", "logging", "sentry"),
        "styles": ("root-cause", "fail-fast", "observability"),
        "task_kind": "debugging",
        "prompts": (
            "테스트가 간헐적으로 실패하는 원인을 찾아줘",
            "API 응답이 느려지는 병목을 추적해줘",
            "배포 후 환경 변수 누락 오류를 진단해줘",
        ),
        "results": (
            "실패 재현 조건을 고정하고 로그 지점을 좁혀 원인을 확인했다.",
            "쿼리 시간과 외부 호출 시간을 나누어 병목 구간을 분리했다.",
            "시작 시점 검증을 추가해 누락 설정을 즉시 알리도록 했다.",
        ),
        "choices": (
            "증상 설명보다 실제 실패 메시지와 경로를 먼저 기록했다.",
            "조용한 fallback 대신 필요한 설정이 없으면 명확히 실패하게 했다.",
            "재현 명령을 남겨 다음 분석에서 같은 조건을 다시 확인할 수 있게 했다.",
        ),
    },
    "planning": {
        "frameworks": ("roadmap", "kanban", "milestone"),
        "styles": ("risk-first", "incremental", "scope-control"),
        "task_kind": "planning",
        "prompts": (
            "RAG 챗봇 구현 일정을 단계별로 나눠줘",
            "데모 영상에 필요한 기능 점검표를 만들어줘",
            "보고서 작성 전에 실험 결과 정리 계획을 세워줘",
        ),
        "results": (
            "필수 요구사항을 먼저 묶고 확장 기능은 검증 가능한 단위로 분리했다.",
            "녹화 흐름과 확인해야 할 화면 상태를 순서대로 정리했다.",
            "표, 근거 문장, 실패 사례를 먼저 모으는 작성 순서를 제안했다.",
        ),
        "choices": (
            "평가 기준과 직접 연결되는 산출물을 우선순위로 두었다.",
            "위험한 변경은 뒤로 미루고 읽기 전용 점검부터 진행하도록 나눴다.",
            "각 단계마다 완료 조건을 명시해 범위가 늘어나지 않게 했다.",
        ),
    },
    "ai_modeling": {
        "frameworks": ("openai", "pinecone", "rag"),
        "styles": ("retrieval", "evaluation", "prompting"),
        "task_kind": "ai_modeling",
        "prompts": (
            "임베딩 검색 결과를 바탕으로 답변에 출처를 붙여줘",
            "top_k 변화에 따른 RAG 답변 품질을 비교해줘",
            "네임스페이스별 검색 결과가 섞이지 않게 설계해줘",
        ),
        "results": (
            "검색 문서의 text, title, url을 분리해 답변 컨텍스트와 출처로 사용했다.",
            "동일 질문을 여러 검색 설정으로 실행할 수 있는 비교 흐름을 만들었다.",
            "사용자 선택에 따라 쿼리 대상 네임스페이스를 명시적으로 전달했다.",
        ),
        "choices": (
            "출처는 모델이 만들지 않고 검색 메타데이터에서만 가져오도록 했다.",
            "temperature를 낮춰 같은 컨텍스트에서 재현 가능한 답변을 우선했다.",
            "도메인 분리가 평가에서 보이도록 네임스페이스 이름을 그대로 기록했다.",
        ),
    },
}


def generate_logs(per_namespace: int = 60) -> list[CodingLog]:
    if per_namespace < 1:
        raise ValueError("per_namespace must be at least 1")

    logs: list[CodingLog] = []
    for namespace in NAMESPACES:
        blueprint = _NAMESPACE_BLUEPRINTS[namespace]
        for index in range(1, per_namespace + 1):
            log_id = f"{namespace}-{index:04d}"
            prompt_index = (index - 1) % len(blueprint["prompts"])
            score = ((index - 1) % 5) + 1

            # 데모 질의는 테스트와 보고서에서 바로 찾을 수 있게 첫 번째 frontend 로그에 고정합니다.
            if namespace == "frontend" and index == 1:
                prompt = "간단한 할 일 관리 웹앱을 만들어줘"
                score = 5
            else:
                prompt = blueprint["prompts"][prompt_index]

            logs.append(
                CodingLog(
                    id=log_id,
                    namespace=namespace,
                    prompt=prompt,
                    result_summary=f"{blueprint['results'][prompt_index]} 반복 사례 {index:02d}의 요구를 반영했다.",
                    design_choices=blueprint["choices"][prompt_index],
                    feedback_reason=f"사용자가 {namespace} 작업 결과의 완성도와 설명 가능성을 {score}점으로 평가했다.",
                    user_score=score,
                    framework=blueprint["frameworks"][(index - 1) % len(blueprint["frameworks"])],
                    style=blueprint["styles"][(index - 1) % len(blueprint["styles"])],
                    task_kind=blueprint["task_kind"],
                    created_at=f"2026-05-{((index - 1) % 28) + 1:02d}",
                    title=f"{namespace} feedback log #{index:03d}",
                    url=f"log://{namespace}/{log_id}",
                )
            )

    return logs
