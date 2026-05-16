# PRD: 사용자 피드백 기반 코딩 에이전트 RAG 시스템

## 1. 문서 목적

이 문서는 개인 과제인 "Pinecone과 LLM을 결합한 출처 추적 RAG 챗봇"을 충족하기 위한 제품 요구사항 문서다. 프로젝트는 일반 문서 질의응답 챗봇이 아니라, 코딩 에이전트의 과거 작업 로그와 사용자 만족도 점수를 검색 근거로 사용하는 RAG 시스템으로 설계한다.

핵심 목표는 새 코딩 요청이 들어왔을 때 과거에 사용자가 높은 점수를 준 유사 작업 사례를 Pinecone에서 검색하고, 검색된 사례를 출처로 제시하면서 새 작업 지침 또는 결과 설명에 반영하는 것이다.

## 2. 프로젝트 한 줄 설명

사용자가 1~5점으로 평가한 과거 코딩 작업 로그를 RAG 지식베이스로 저장하고, 새 요청에서 같은 작업 도메인의 고평점 사례를 검색해 일관된 코딩 결과를 유도하는 출처 추적 코딩 에이전트 보조 시스템.

## 3. 문제 정의

일반 LLM 또는 코딩 에이전트는 같은 프롬프트를 받아도 세션마다 결과 스타일, 구현 범위, 파일 구조, 세부 기능이 달라질 수 있다. 사용자가 이전에 어떤 결과를 좋아했는지 모델이 기억하지 못하면, 같은 요청에서도 사용자 선호가 재현되지 않는다.

이 프로젝트는 이 문제를 RAG로 해결한다. 과거 작업 로그를 벡터 DB에 저장하고, 새 요청과 유사한 고평점 로그를 검색해 컨텍스트로 제공한다. 그러면 모델은 "이 사용자가 과거에 좋아했던 작업 방식"을 근거로 삼아 더 일관된 결과를 생성할 수 있다.

## 4. 대상 사용자

- 코딩 에이전트를 반복적으로 사용하는 개인 개발자
- 프론트엔드, 백엔드, 디버깅, 계획 수립, AI 모델링 작업에서 일관된 결과를 원하는 사용자
- 과거 작업 선호를 명시적으로 저장하고 다시 활용하고 싶은 사용자

## 5. 성공 기준

프로젝트는 다음 기준을 만족해야 한다.

- Pinecone에 300개 이상의 코딩 작업 로그 청크를 적재한다.
- 단일 Pinecone 인덱스 안에서 5개 작업 도메인 네임스페이스를 운영한다.
- 각 벡터 레코드는 `text`, `title`, `url` 메타데이터를 반드시 포함한다.
- 사용자 만족도 점수는 네임스페이스가 아니라 metadata인 `user_score`로 저장한다.
- RAG 응답은 실제 검색된 로그의 `title`, `url`을 출처로 첨부한다.
- 같은 프롬프트에 대해 RAG 버전과 Vanilla LLM 버전을 비교하는 스크립트 또는 UI를 제공한다.
- 보고서에는 최소 5쌍의 RAG vs Vanilla 비교 사례를 포함한다.

## 6. 네임스페이스 설계

Pinecone 인덱스는 하나만 사용하고, 작업 도메인별로 네임스페이스를 나눈다.

| Namespace | 의미 | 예시 작업 |
| --- | --- | --- |
| `frontend` | 웹 UI와 사용자 화면 구현 | todo 앱, 랜딩 페이지, 대시보드 |
| `backend` | API, DB, 서버 로직 구현 | FastAPI, 인증, CRUD API |
| `debugging` | 오류 분석과 수정 | traceback 분석, 테스트 실패 수정 |
| `planning` | 구현 전 설계와 작업 계획 | PRD, 구현 계획, 아키텍처 설계 |
| `ai_modeling` | ML/DL 모델링과 실험 코드 | PyTorch 학습, metric 분석, 전처리 |

이 구조는 과제의 "의미 있는 2개 이상의 네임스페이스" 요구사항을 만족한다. 점수별 네임스페이스를 만들지 않는 이유는 점수는 작업 도메인이 아니라 검색 조건이기 때문이다.

## 7. 데이터셋 요구사항

### 7.1 데이터 규모

최소 300개 이상의 코딩 작업 로그 청크를 생성한다. 각 네임스페이스에는 최소 60개 이상의 로그를 넣어 도메인별 검색이 가능하도록 한다.

### 7.2 로그 스키마

각 작업 로그는 다음 필드를 가진다.

```json
{
  "id": "frontend-0042",
  "namespace": "frontend",
  "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
  "result_summary": "좌측 필터와 우측 작업 목록을 가진 React todo 앱을 구현했다.",
  "design_choices": "차분한 색상, 8px 이하 border radius, 완료/진행/대기 필터, 빈 상태 UI",
  "feedback_reason": "사용자가 화면 구성이 명확하고 모바일 대응이 좋다고 평가했다.",
  "user_score": 5,
  "framework": "react",
  "style": "minimal-dashboard",
  "task_kind": "web_app",
  "created_at": "2026-05-16",
  "title": "frontend task #042 - todo web app",
  "url": "log://frontend/frontend-0042"
}
```

### 7.3 벡터화 대상 text

임베딩에는 다음 내용을 결합한 `text`를 사용한다.

```text
사용자 요청:
...

작업 결과 요약:
...

구현 선택:
...

사용자 평가:
점수: 5
이유: ...
```

이렇게 구성하면 단순한 점수 검색이 아니라, 프롬프트 의미와 작업 결과 특징을 함께 검색할 수 있다.

## 8. 인덱스 설계 요구사항

### 8.1 임베딩 모델

임베딩 모델은 과제 조건에 맞춰 `text-embedding-3-small`을 기본으로 사용한다.

- dimension: `1536`
- 선택 이유: 비용이 낮고 300개 이상 작업 로그 검색에는 충분하다.
- 대안: `text-embedding-3-large`는 더 높은 표현력을 기대할 수 있지만 dimension과 비용이 커진다.

### 8.2 거리 측정 기준

Pinecone metric은 `cosine`을 사용한다.

- OpenAI 임베딩의 의미적 유사도 검색에는 방향 기반 비교인 cosine이 적합하다.
- Euclidean은 벡터 크기 차이에 영향을 받아 의미 유사도 설명이 직관적이지 않다.
- Dot product는 벡터 정규화와 크기 영향에 대한 추가 설명이 필요해 이 과제의 기본 설계로는 cosine보다 덜 명확하다.

### 8.3 Upsert

작업 로그는 100개 단위 batch upsert로 적재한다. 각 ID는 `namespace-index` 형식으로 고정해 같은 스크립트를 여러 번 실행해도 중복이 생기지 않게 한다.

## 9. 핵심 사용자 흐름

### 9.1 작업 로그 적재

1. 가상 코딩 작업 로그 JSONL 파일을 읽는다.
2. 각 로그에서 namespace를 확인한다.
3. `text`를 임베딩한다.
4. `text`, `title`, `url`, `user_score`, `framework`, `style`, `task_kind`, `created_at`을 metadata로 저장한다.
5. 100개씩 batch upsert한다.

### 9.2 RAG 질의

1. 사용자가 새 코딩 요청을 입력한다.
2. 사용자가 UI에서 namespace를 선택하거나, 시스템이 간단한 규칙으로 namespace를 추론한다.
3. 선택된 namespace에서 query embedding으로 Pinecone 검색을 수행한다.
4. 기본 필터로 `user_score >= 4`를 적용한다.
5. 검색된 로그를 컨텍스트로 묶는다.
6. `gpt-4.1-mini`가 컨텍스트 기반 답변을 생성한다.
7. 답변 끝에 `Sources` 섹션으로 검색된 작업 로그 출처를 붙인다.

### 9.3 RAG vs Vanilla 비교

1. 같은 프롬프트를 RAG 경로에 입력한다.
2. 같은 프롬프트를 Pinecone 검색 없이 Vanilla LLM에 입력한다.
3. 두 결과를 나란히 표시한다.
4. 결과를 다음 기준으로 평가한다.

| 비교 기준 | 설명 |
| --- | --- |
| 선호 반영 | 과거 고평점 작업의 스타일과 구조가 반영되었는가 |
| 기능 일관성 | 과거 좋은 사례에서 중요했던 기능이 유지되었는가 |
| 출처 표시 | 어떤 과거 로그를 근거로 삼았는지 표시되는가 |
| 재현성 | 새 세션에서도 유사한 결과 방향이 유지되는가 |
| 실패 여부 | 검색 결과가 부적절할 때 답변 품질이 떨어지는가 |

## 10. 대표 데모 시나리오

대표 데모는 `frontend` 네임스페이스에서 수행한다.

### 10.1 과거 고평점 로그

프롬프트:

```text
간단한 할 일 관리 웹앱을 만들어줘
```

사용자 점수:

```text
5점
```

고평점 이유:

```text
레이아웃이 명확하고, 상태 필터가 있으며, 모바일에서도 보기 좋고, 과한 장식 없이 실사용 화면처럼 보인다.
```

### 10.2 새 세션 비교

새 세션에서 같은 프롬프트를 입력한다.

RAG 버전은 `frontend` 네임스페이스에서 `user_score >= 4` 조건으로 유사 로그를 검색한다. 검색된 로그에 있던 레이아웃, 색상, 기능, 반응형 요구사항을 새 작업 지침에 반영한다.

Vanilla 버전은 검색 없이 같은 프롬프트만 사용한다.

### 10.3 기대되는 비교 결과

- RAG 결과는 과거 5점 작업과 유사한 레이아웃과 기능 구성을 유지한다.
- Vanilla 결과는 일반적인 todo 앱은 만들 수 있지만, 사용자가 좋아했던 세부 선호를 안정적으로 재현하지 못한다.
- RAG 결과에는 실제 검색된 작업 로그의 `Sources`가 붙는다.

## 11. RAG 모듈 요구사항

과제 요구사항에 맞춰 다음 3개 함수를 독립적으로 구현한다.

### 11.1 retrieve

```python
retrieve(query, top_k, namespace) -> (docs, sources)
```

책임:

- 쿼리 임베딩 생성
- Pinecone query 실행
- `include_metadata=True` 사용
- metadata에서 `text`, `title`, `url` 추출
- 문서 목록과 출처 목록 분리 반환

### 11.2 prompt_with_context_builder

```python
prompt_with_context_builder(query, docs) -> prompt
```

책임:

- 검색된 과거 작업 로그를 구분자로 결합
- "검색된 과거 작업 로그에 근거해 답하라"는 지시 포함
- 검색 근거에 없는 내용을 과거 사실처럼 꾸미지 말라는 지시 포함

### 11.3 question_answering

```python
question_answering(prompt, sources, chat_model) -> answer_with_citations
```

책임:

- `gpt-4.1-mini` 호출
- `temperature=0` 사용
- 답변 뒤에 실제 검색된 sources 자동 첨부

## 12. 데이터 수명주기 요구사항

다음 기능을 별도 스크립트 또는 데모 명령으로 제공한다.

| 기능 | 요구사항 |
| --- | --- |
| Update | 특정 ID의 metadata 또는 vector를 `index.update()`로 수정 |
| ID delete | `ids=[...]` 방식으로 특정 로그 삭제 |
| Filter delete | `filter={"user_score": {"$lt": 2}}` 같은 조건으로 삭제 |
| Namespace delete | 데모용 namespace에서 `delete_all=True` 실행 |
| Fetch vs Query | 같은 로그를 ID fetch와 semantic query로 가져오고 결과/속도/RU 차이 설명 |

실제 주요 데이터가 지워지는 것을 피하기 위해 삭제 시연은 `demo_lifecycle` 전용 namespace에서만 수행한다.

## 13. 확장 기능 요구사항

최소 2개 이상을 구현해야 하므로, 본 프로젝트는 다음 3개를 목표로 한다.

### 13.1 메타데이터 필터링 기반 RAG

지원 필터:

- `user_score >= 4`
- `framework == "react"`
- `task_kind in ["web_app", "dashboard"]`
- `created_at >= "2026-01-01"`

Pinecone 연산자는 `$gte`, `$eq`, `$in`을 최소 포함한다.

### 13.2 UI 구현

Streamlit UI를 제공한다.

필수 화면 요소:

- 사용자 프롬프트 입력
- namespace 선택
- top_k 선택
- 최소 점수 선택
- RAG 답변과 Vanilla 답변 비교
- 검색된 Sources 표시

### 13.3 top_k 튜닝 실험

`top_k = 1, 3, 5, 10`을 비교한다. 검색 로그 수가 많아질수록 컨텍스트 품질과 답변 일관성이 어떻게 달라지는지 기록한다.

## 14. 보고서 요구사항 매핑

| 과제 요구 | 본 프로젝트에서의 대응 |
| --- | --- |
| 출처 추적 RAG | 검색된 코딩 작업 로그의 `title`, `url`을 Sources로 첨부 |
| 300개 이상 청크 | 5개 namespace에 각 60개 이상 로그 적재 |
| 네임스페이스 | `frontend`, `backend`, `debugging`, `planning`, `ai_modeling` |
| Batch Upsert | 100개 단위 upsert |
| Update/Delete | lifecycle demo 스크립트에서 시연 |
| Fetch vs Query | ID 기반 조회와 의미 기반 검색 비교 |
| 3단계 RAG | retrieve / prompt builder / question answering 분리 |
| RAG vs Vanilla | 동일 프롬프트 비교 UI와 비교 스크립트 |
| 확장 기능 | metadata filter, UI, top_k 튜닝 |

## 15. 비기능 요구사항

- API 키는 `.env`로 관리하고 저장소에 포함하지 않는다.
- `.env.example`을 제공한다.
- 데이터 적재는 멱등하게 작성한다.
- OpenAI chat model은 과제 조건에 맞춰 `gpt-4.1-mini`를 사용한다.
- 임베딩은 기본적으로 한 번만 생성되도록 캐시 또는 고정 ID upsert를 사용한다.
- 검색 결과가 없으면 조용히 Vanilla로 fallback하지 않고, 검색 실패 사실을 명확히 표시한다.

## 16. 데모 영상 구성안

4~6분 영상은 다음 순서로 구성한다.

| 시간 | 내용 |
| --- | --- |
| 0:00~0:30 | 프로젝트 목적: 코딩 에이전트의 사용자 선호를 RAG로 재사용 |
| 0:30~1:30 | namespace 5개와 Pinecone index stats 확인 |
| 1:30~2:20 | batch upsert, update, delete, fetch vs query 시연 |
| 2:20~4:20 | RAG 챗봇 흐름과 Sources 표시 시연 |
| 4:20~5:30 | RAG vs Vanilla todo 웹앱 프롬프트 비교 |
| 5:30~6:00 | metadata filter, top_k 실험, 한계 요약 |

## 17. 범위에서 제외하는 것

- 실제 브라우저에서 코딩 에이전트가 완성 앱을 자동 배포하는 기능은 필수 범위에서 제외한다.
- 사용자별 계정 시스템과 로그인은 구현하지 않는다.
- 실제 Codex 대화 기록 자동 수집은 구현하지 않는다. 본 과제에서는 가상 코딩 작업 로그 300개 이상을 사용한다.
- 점수 예측 모델을 따로 학습하지 않는다. 점수는 metadata filter로 활용한다.

## 18. 주요 리스크와 대응

| 리스크 | 대응 |
| --- | --- |
| 가상 데이터가 너무 인위적으로 보일 수 있음 | 프롬프트, 결과 요약, 피드백 이유를 다양하게 작성하고 5개 도메인으로 분산 |
| RAG 결과가 Vanilla와 큰 차이를 보이지 않을 수 있음 | 대표 데모를 시각 차이가 분명한 `frontend` todo 웹앱으로 선택 |
| 출처가 LLM이 만든 것처럼 보일 수 있음 | Sources는 LLM 생성이 아니라 코드가 검색 결과 metadata에서 직접 첨부 |
| 삭제 시연 중 주요 데이터 손상 | lifecycle 전용 임시 namespace에서만 delete 시연 |
| 과제의 문서 Q&A 기대와 다르게 보일 수 있음 | 보고서에서 작업 로그도 출처 가능한 문서이며, RAG의 retrieve-augment-generate 구조를 명확히 설명 |

## 19. 최종 산출물

- 소스코드
  - 인덱스 초기화
  - 데이터 생성/적재
  - RAG 모듈
  - lifecycle demo
  - RAG vs Vanilla 비교
  - Streamlit UI
- README.md
- `.env.example`
- 데모 영상 MP4
- A4 5~7페이지 PDF 보고서

## 20. 승인 기준

이 PRD는 다음 조건이 만족되면 구현 계획 단계로 넘어갈 수 있다.

- 프로젝트 주제가 "사용자 피드백 기반 코딩 에이전트 RAG"로 확정된다.
- 네임스페이스 5개가 확정된다.
- 점수는 namespace가 아니라 metadata로 저장하는 설계가 확정된다.
- 대표 데모는 `frontend` todo 웹앱 비교로 진행한다.
- 확장 기능은 metadata filtering, UI, top_k 튜닝으로 진행한다.
