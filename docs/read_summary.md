# read.md 정리본

이 문서는 `read.md` 원문 과제 요구사항을 제출 준비용으로 다시 정리한 것이다. 원문은 과제 기준이므로 그대로 보존하고, 실제 구현/발표/보고서에서는 이 체크리스트를 기준으로 빠진 항목을 확인한다.

## 1. 과제 핵심

- 주제: Pinecone과 OpenAI LLM을 결합한 출처 추적 RAG 챗봇.
- 목표: 순수 LLM 답변과 달리, 검색된 근거에 기반해 답하고 `Sources`를 함께 제시하는 시스템 구현.
- 필수 모델:
  - 임베딩: `text-embedding-3-small` 또는 `text-embedding-3-large`
  - 답변 생성: `gpt-4.1-mini`
- 제출물:
  - 소스코드
  - 4-6분 데모 영상
  - A4 5-7페이지 PDF 보고서

본 프로젝트에서는 "사용자 피드백을 저장하고 다음 코딩 작업에 재사용하는 Feedback Coding Agent RAG"로 해석하면 된다. 일반 지식이 아니라 사용자의 과거 점수/선호/작업 결과를 근거로 삼는다는 점이 RAG 적합성의 핵심이다.

## 2. 필수 구현 체크리스트

### A. Pinecone 인덱스와 데이터 적재

- Pinecone serverless index 생성.
- 임베딩 모델 차원과 Pinecone `dimension` 일치:
  - `text-embedding-3-small`: 1536
  - `text-embedding-3-large`: 3072
- `metric` 선택 근거를 코드 주석과 보고서에 명시.
  - OpenAI 텍스트 임베딩 검색에는 일반적으로 `cosine`이 적합하다고 설명.
  - `euclidean`, `dotproduct`가 왜 덜 적합한지도 비교.
- 최소 300개 이상의 chunk 또는 로그 벡터 적재.
- 모든 벡터 metadata에 `text`, `title`, `url` 또는 출처 식별자 포함.
- batch upsert 구현.
  - 예: 100개씩 묶어 업로드.
  - 단건 upsert 반복은 감점 가능.
- 적재 스크립트는 멱등적으로 작성.
  - 같은 스크립트를 다시 실행해도 중복이 생기지 않아야 함.

### B. 네임스페이스 기반 분리

- 최소 2개 이상의 의미 있는 namespace 사용.
- 본 프로젝트 추천 namespace:
  - `frontend`
  - `backend`
  - `debugging`
  - `planning`
  - `ai_modeling`
- 사용자의 요청 또는 옵션에 따라 적절한 namespace를 선택해 검색해야 함.
- 데모에서는 `describe_index_stats()`나 UI를 통해 namespace별 벡터 수를 보여주는 것이 좋음.

### C. 데이터 수명주기 관리

다음을 모두 코드와 데모에서 보여야 한다.

- 특정 ID의 metadata 또는 vector update.
- ID 기반 delete: `ids=[...]`
- metadata filter 기반 delete: `filter={...}`
- namespace 전체 delete: `delete_all=True`
- 같은 데이터에 대한 `fetch`와 `query` 차이 비교.
  - `fetch`: ID를 알고 있을 때 직접 조회.
  - `query`: 질문 임베딩과 의미적으로 가까운 문서 검색.
  - 가능하면 속도, 결과 형태, RU 비용 차이를 함께 설명.

### D. RAG 3단계 모듈식 구현

세 함수는 책임이 분리되어 있어야 한다.

| 함수 | 역할 |
| --- | --- |
| `retrieve(query, top_k, namespace)` | 쿼리 임베딩 생성, Pinecone query, 검색 문서와 source 분리 |
| `prompt_with_context_builder(query, docs)` | 검색 문서를 프롬프트 컨텍스트로 결합하고 근거 기반 답변 지시 생성 |
| `question_answering(prompt, sources, chat_model)` | `gpt-4.1-mini` 호출, 답변 생성, `Sources` 자동 첨부 |

보고서에는 각 함수의 코드 일부와 책임 경계를 설명해야 한다.

### E. RAG vs Vanilla 비교

- 같은 질문을 두 방식으로 비교해야 한다.
  - RAG: Pinecone 검색 컨텍스트 포함.
  - Vanilla: 검색 없이 LLM에 직접 질문.
- 최소 5쌍 이상의 비교 사례를 보고서에 포함.
- 분석 기준:
  - 출처 유무
  - 사실 정확도
  - 사용자 과거 선호 반영 여부
  - 환각 감소 여부
  - RAG가 실패한 경우의 원인

## 3. 확장 기능 체크리스트

아래 중 최소 2개 이상 필요하다. 본 프로젝트에서는 3개 이상을 증빙하는 편이 안전하다.

| 확장 기능 | 증빙 방법 |
| --- | --- |
| metadata filtering | `user_score`, `framework`, `task_kind`, 날짜 등으로 검색 범위 제한 |
| UI 구현 | Streamlit 또는 웹 UI에서 질문, namespace, top_k, Sources 표시 |
| top_k 실험 | `top_k=1/3/5/10` 비교 결과 표 작성 |
| RU 비용 모니터링 | Pinecone 응답 또는 실험 로그로 비용/검색 범위 논의 |
| multi-turn | 이전 대화 기반 후속 질문 처리 |
| reranking | 크게 검색한 뒤 상위 문서를 재정렬 |
| hybrid search | 벡터 검색과 키워드 검색 결합 |
| metric 비교 | cosine과 다른 metric의 검색 결과 차이 비교 |

## 4. 데모 영상 구성안

영상은 4-6분이므로 "요구사항 증빙" 중심으로 짧게 보여준다.

| 시간 | 내용 |
| --- | --- |
| 0:00-0:30 | 프로젝트 목적: 사용자 피드백 기반 코딩 에이전트 RAG |
| 0:30-1:20 | Pinecone index, 300개 이상 데이터, namespace 분리 확인 |
| 1:20-2:10 | batch upsert와 metadata 구조 설명 |
| 2:10-3:00 | update, delete 3종, fetch vs query 시연 |
| 3:00-4:10 | RAG 3단계 함수 흐름과 Sources 포함 답변 시연 |
| 4:10-5:10 | RAG vs Vanilla 5쌍 중 대표 1-2개 비교 |
| 5:10-6:00 | 확장 기능: UI, metadata filter, top_k 실험 결과 |

데모에서는 단순히 "작동한다"보다 "평가 기준의 각 항목이 어디에서 증명되는지"를 보여주는 것이 중요하다.

## 5. 보고서 구성안

보고서는 A4 5-7페이지로 작성한다.

### 1. 서론

- 순수 LLM의 한계:
  - 환각
  - 학습 시점 고정
  - 출처 부재
- RAG가 이를 보완하는 방식.
- 왜 사용자 피드백 코딩 로그가 RAG에 적합한지 설명.

### 2. 배경 지식

- Pinecone index와 namespace.
- Fetch vs Query.
- RU 비용 개념.
- cosine, euclidean, dotproduct 비교.
- Retrieve -> Augment -> Generate 흐름.

### 3. 시스템 설계

- 데이터 적재 파이프라인 다이어그램.
- 질의 시점 RAG 흐름 다이어그램.
- namespace 설계 의도.
- metadata schema.
- chunk 또는 로그 단위 설계 근거.

### 4. 구현 상세

- 인덱스 생성:
  - model
  - dimension
  - metric
- batch upsert:
  - batch size
  - idempotent ID 설계
- RAG 3개 함수:
  - `retrieve`
  - `prompt_with_context_builder`
  - `question_answering`
- update/delete/fetch/query 구현.
- 확장 기능 구현.

### 5. 결과 및 분석

- RAG vs Vanilla 5쌍 비교 표.
- 검색된 context 품질이 답변에 미친 영향.
- 좋은 검색 사례와 나쁜 검색 사례.
- top_k 또는 filter 실험 결과.
- RAG가 실패하거나 약했던 사례도 정직하게 포함.

### 6. 고찰

- 한계:
  - 검색 실패 시 답변 품질 저하.
  - 로그 품질과 metadata 품질에 의존.
  - context가 길어질수록 잡음 가능성 증가.
- 운영 고려사항:
  - RU 비용.
  - stale vector update/delete.
  - API key 보안.
- 향후 개선:
  - agent 기반 multi-step retrieval.
  - reranking.
  - 실제 장기 사용자 로그 확장.

## 6. 평가 기준 요약

### 소스코드 45점

| 항목 | 배점 | 핵심 |
| --- | ---: | --- |
| 인덱스 설계 및 데이터 적재 | 8 | 300개 이상, batch upsert, dimension/metric 근거, metadata |
| namespace 활용 | 6 | 의미 있는 2개 이상 namespace와 선택 검색 |
| 데이터 수명주기 | 6 | update, delete 3종, fetch vs query |
| RAG 3단계 모듈식 구현 | 12 | 세 함수 분리, Sources 자동 첨부 |
| 확장 기능 | 8 | 2개 이상, 가능하면 3개 이상 |
| 코드 품질 | 5 | 모듈화, 주석, README, 보안, 멱등성 |

### 데모 영상 20점

| 항목 | 배점 | 핵심 |
| --- | ---: | --- |
| namespace 및 lifecycle 시연 | 6 | 상태 변화를 실제로 보여주기 |
| RAG 챗봇 시연 | 8 | 3단계 함수 흐름과 Sources 강조 |
| RAG vs Vanilla 및 발표 품질 | 6 | 같은 질문 비교와 차이 분석 |

### 보고서 35점

| 항목 | 배점 | 핵심 |
| --- | ---: | --- |
| 배경 지식 및 시스템 설계 | 12 | 개념 설명, metric 비교, 다이어그램 |
| 구현 상세 | 8 | 설계 결정 근거와 코드 스니펫 |
| RAG vs Vanilla 분석 | 10 | 5쌍 이상, 환각/출처/정확도 분석 |
| 형식 및 완성도 | 5 | 5-7페이지, 표/그림/참고문헌 |

## 7. 제출 전 주의사항

- `.env`와 실제 API key는 절대 제출하지 않는다.
- `.env.example`에는 placeholder만 둔다.
- 보고서에 AI 도구 사용 범위를 정직하게 적는다.
- Sources는 LLM이 만들어낸 가짜 출처가 아니라 Pinecone metadata에서 온 값이어야 한다.
- 의료/법률/금융 같은 민감 도메인을 선택하면 면책 문구가 필요하다.
- 최종 제출 전에는 다음을 확인한다.
  - 300개 이상 벡터가 실제 Pinecone에 적재되어 있는가.
  - namespace별 분리가 보이는가.
  - update/delete/fetch/query 증빙이 있는가.
  - RAG vs Vanilla 비교 5쌍이 있는가.
  - PDF 보고서가 5-7페이지인가.
  - 데모 영상이 4-6분인가.

## 8. 이 프로젝트에서 강조할 포인트

- "좋은 작업물에 5점을 준 사용자 피드백"을 RAG memory로 저장한다.
- 다음 세션에서 같은 요청이 들어오면 과거 고평점 작업의 패턴을 검색한다.
- RAG를 쓰는 경우와 쓰지 않는 경우를 같은 프롬프트로 비교한다.
- 차이는 단순 디자인 취향뿐 아니라 다음 항목까지 보여주는 것이 좋다.
  - 어떤 기능을 구현했는가
  - 어떤 로직을 넣었는가
  - 어떤 UI/UX 선택을 반복했는가
  - 어떤 과거 피드백이 근거로 사용되었는가
  - Sources가 어떤 저장 기록을 가리키는가
