# Feedback Coding Agent RAG 보고서 개요

> 권장 분량: A4 5-7페이지. 각 섹션은 과제 평가 기준의 키워드가 직접 드러나도록 작성한다.

## 1. 서론

- 순수 LLM의 한계: 환각, 학습 시점 고정, 출처 부재.
- RAG가 이를 보완하는 방식: Retrieve -> Augment -> Generate 흐름으로 검색된 근거에 기반한 답변 생성.
- 프로젝트 주제: 사용자 피드백 코딩 에이전트 RAG.
- 도메인 적합성: 과거 코딩 작업 로그와 1-5점 피드백은 최신/개인화 맥락이어서 일반 LLM이 알 수 없고, 출처 추적이 중요함.
- 최종 목표: Pinecone에 저장된 과거 로그를 검색해 코딩 질문에 근거 있는 답변과 Sources를 제공.

## 2. 배경 지식

### 2.1 Pinecone 인덱스와 네임스페이스

- 인덱스는 같은 차원/metric을 공유하는 벡터 저장 공간.
- 네임스페이스는 하나의 인덱스 안에서 도메인별 데이터를 논리적으로 분리하는 단위.
- 본 프로젝트 네임스페이스: `frontend`, `backend`, `debugging`, `planning`, `ai_modeling`.
- 실제 적재 후 보고서에 `describe_index_stats()` 출력 또는 캡처를 넣어 namespace별 60개, 총 300개 구조를 설명.

### 2.2 Fetch vs Query

- Fetch: ID를 알고 있을 때 특정 벡터/메타데이터를 직접 조회.
- Query: 질문 임베딩을 기준으로 의미적으로 가까운 벡터를 검색.
- 같은 데이터에 대해 결과, 사용 목적, 속도, 그리고 Pinecone 응답에 RU 정보가 제공되는 경우의 Read Unit 차이를 `lifecycle_demo.py` 결과로 비교.

### 2.3 RU(Read Unit)

- Query/Fetch 같은 읽기 작업에서 Pinecone이 과금 또는 사용량 측정에 활용하는 단위.
- `top_k`, metadata 포함 여부, 검색 범위가 비용에 영향을 줄 수 있음을 설명.
- 본 구현의 `top_k` 실험은 RU 실측이 아니라 출처 수, 상위 출처, 답변 길이, 성공/실패 상태를 기록하므로, RU는 Pinecone 응답/문서 기반의 운영 고려사항으로 별도 논의한다.

### 2.4 거리 측정 기준 비교

| Metric | 의미 | 본 프로젝트 적합성 |
| --- | --- | --- |
| Cosine | 벡터 방향 기반 의미 유사도 | OpenAI 임베딩 텍스트 검색에 적합해 선택 |
| Euclidean | 벡터 간 절대 거리 | 의미 방향보다 크기/거리 차이에 영향을 받을 수 있어 덜 적합 |
| Dot product | 방향과 벡터 크기를 함께 반영 | 정규화 조건이 명확하지 않으면 norm 영향이 커질 수 있어 덜 적합 |

- `text-embedding-3-small`의 dimension 1536과 Pinecone 인덱스 dimension 1536이 일치해야 함을 명시.

### 2.5 RAG 3단계

- Retrieve: 쿼리 임베딩 -> Pinecone query -> 문서와 출처 추출.
- Augment: 검색된 로그를 프롬프트 컨텍스트로 결합.
- Generate: `gpt-4.1-mini`, `temperature=0`으로 답변 생성 후 코드에서 Sources 첨부.

## 3. 시스템 설계

### 3.1 전체 아키텍처

- 데이터 적재 파이프라인 다이어그램:
  `generate_sample_logs.py -> coding_logs.jsonl -> embedding -> batch upsert -> Pinecone namespace`
- 질의 시점 RAG 흐름 다이어그램:
  `사용자 질문 -> namespace 선택/filter -> retrieve -> prompt_with_context_builder -> question_answering -> answer + Sources`

### 3.2 데이터셋과 메타데이터 스키마

- 데이터 크기: 300개 로그, namespace당 60개.
- 주요 필드: `id`, `namespace`, `prompt`, `result_summary`, `design_choices`, `feedback_reason`, `user_score`, `framework`, `style`, `task_kind`, `created_at`, `title`, `url`, `text`.
- 출처 추적 필수 메타데이터: `text`, `title`, `url`.
- 1-5점 피드백이 검색 필터와 답변 품질 해석에 어떻게 사용되는지 설명.

### 3.3 네임스페이스 설계 의도

| Namespace | 의도 | 예시 질문 |
| --- | --- | --- |
| `frontend` | UI/컴포넌트/접근성 작업 분리 | todo 앱 UI 구현 |
| `backend` | API/CRUD/서비스 계층 작업 분리 | 피드백 CRUD API 구현 |
| `debugging` | 실패 원인/로그/테스트 진단 분리 | pytest 실패 분석 |
| `planning` | PRD/일정/보고서 계획 분리 | PRD 작성 계획 |
| `ai_modeling` | RAG/검색/모델 설정 분리 | PyTorch 또는 RAG 모델링 방향 |

### 3.4 확장 기능 설계

- Metadata filter: 코드 수준에서는 `user_score`, `framework`, `task_kind`, `created_at_yyyymmdd` 기반 필터를 지원한다.
- UI: Streamlit에서 namespace, top_k, minimum `user_score` 필터, RAG/Vanilla 비교, Sources를 노출한다.
- top_k experiment: `top_k=1/3/5/10` 변화에 따른 출처 수, 상위 출처, 답변 길이, 성공/실패 상태를 분석한다.

## 4. 구현 상세

### 4.1 인덱스 생성

- `scripts/init_index.py` 설명.
- 모델: `text-embedding-3-small`.
- 차원: 1536.
- Metric: cosine.
- Euclidean/dot product와 비교해 cosine을 선택한 이유 재강조.

### 4.2 데이터 생성과 batch upsert

- `scripts/generate_sample_logs.py`가 5개 namespace x 60개 로그를 생성.
- `scripts/ingest_logs.py`가 embedding 후 namespace별 upsert 수행.
- Batch size: 100 vectors per batch.
- 멱등성: 안정적인 ID와 `upsert` 사용으로 재실행 시 중복 생성 방지.

### 4.3 RAG 3개 함수 책임 경계

| 함수 | 책임 | 보고서에 넣을 코드 스니펫 |
| --- | --- | --- |
| `retrieve` | 쿼리 임베딩, Pinecone query, metadata에서 docs/sources 분리 | `src/feedback_rag/rag/retrieve.py` |
| `prompt_with_context_builder` | 검색 문서를 구분자로 결합하고 근거 기반 답변 지시 생성 | `src/feedback_rag/rag/prompt.py` |
| `question_answering` | `gpt-4.1-mini` 호출, `temperature=0`, Sources 자동 첨부 | `src/feedback_rag/rag/generate.py` |

### 4.4 Update/Delete와 Fetch vs Query

- `scripts/lifecycle_demo.py` 설명.
- Update: 특정 ID의 메타데이터 갱신.
- Delete 3종:
  - ID 기반 삭제: `ids=[...]`
  - Metadata filter 기반 삭제: `filter={...}`
  - Namespace 전체 삭제: `delete_all=True`
- 삭제는 기본 dry-run, 실제 실행은 `--apply-deletes`.
- Fetch와 Query 결과, 속도, top match, 그리고 응답에 포함될 경우 RU 차이 설명 표 추가.

### 4.5 UI와 비교 스크립트

- Streamlit UI: `PYTHONPATH=src streamlit run ui/streamlit_app.py`.
- Namespace 선택, top_k 조정, minimum `user_score` 필터, Sources 표시.
- `scripts/compare_rag_vanilla.py`로 RAG vs Vanilla 비교.

### 4.6 top_k 실험

- `scripts/topk_experiment.py` 설명.
- 기본은 dry-run, 실제 실행은 `--run`.
- top_k가 커질수록 더 많은 근거를 볼 수 있지만 컨텍스트 길이와 잡음이 늘어날 수 있음을 분석.

## 5. 결과 및 분석

### 5.1 RAG vs Vanilla 비교 표

| 사례 | Namespace | 질문 | RAG 답변 요약 | Vanilla 답변 요약 | 분석 포인트 |
| --- | --- | --- | --- | --- | --- |
| frontend todo | `frontend` | 간단한 todo 앱을 만들 때 과거 피드백에서 무엇을 반영해야 하나? | 검색된 todo/frontend 로그와 Sources 기반으로 상태 분리, 필터, 접근성 언급 | 일반적인 todo 구현 조언 위주 | RAG는 과거 5점 로그와 출처를 사용 |
| backend CRUD | `backend` | 피드백 저장/조회 CRUD API 설계 시 주의점은? | 서비스 계층, 요청/응답 스키마, 멱등 ID 근거 제시 | 일반 REST API 패턴 설명 | 프로젝트 내부 선택 근거 반영 여부 |
| debugging pytest | `debugging` | pytest가 간헐적으로 실패할 때 어떻게 접근했나? | 재현 조건 고정, 로그 지점 축소, fail-fast 환경 검증 출처 포함 | 일반 디버깅 절차 나열 | 과거 로그의 원인 분석 방식 반영 |
| planning PRD | `planning` | RAG 챗봇 PRD/일정 계획은 어떻게 나누는 게 좋은가? | 평가 기준 중심 산출물, 위험 분리, 완료 조건 제시 | 일반 프로젝트 일정 조언 | 과제 루브릭과 연결된 계획성 |
| ai_modeling PyTorch | `ai_modeling` | 모델링 실험에서 top_k와 검색 품질을 어떻게 비교할까? | top_k별 출처 수, 상위 출처, 답변 길이 변화를 근거로 설명 | 일반 실험 조언 | 검색 기반 실험 설계와 답변 구체성 분석 |

### 5.2 검색 컨텍스트 품질 분석

- 좋은 검색 사례: 질문 namespace와 로그 namespace가 일치하고, 높은 `user_score` 로그가 검색되어 답변이 구체화됨.
- 나쁜 검색 사례: namespace 선택이 틀리거나 top_k가 너무 낮아 필요한 로그가 누락되면 답변 품질이 낮아짐.
- Metadata filter가 검색 품질을 개선하는 경우와 과도하게 좁혀 검색 실패를 만드는 경우를 함께 서술.

### 5.3 확장 기능 결과

- UI: 사용자가 namespace/top_k/minimum `user_score`를 바꿔 검색 결과와 Sources 변화를 확인.
- Metadata filter: `$gte`, `$eq`, `$in` 등 조건으로 검색 범위 제한. UI는 minimum `user_score`를 직접 노출하고, 나머지 필터는 코드/API 수준에서 지원.
- top_k experiment: `top_k=1/3/5/10`에서 답변 구체성, 출처 수, 상위 출처 변화, 실패 상태를 비교.

### 5.4 Metric 비교 논의

- 실제 구현 metric은 cosine.
- 보고서에서는 Euclidean/dot product가 같은 텍스트 임베딩 검색에서 왜 덜 적합한지 비교.
- 필요하면 같은 샘플 질문에서 metric별 예상 순위 차이를 설명.

## 6. 고찰

- 한계:
  - 검색이 실패하면 생성 답변도 약해진다.
  - 로그가 짧거나 청킹 경계가 부적절하면 필요한 근거가 누락될 수 있다.
  - 여러 문서의 정보를 종합하는 능력은 검색 품질과 프롬프트 길이에 의존한다.
  - 가상 데이터셋이므로 실제 사용자의 장기 피드백 분포를 완전히 반영하지 못한다.
- 운영 고려사항:
  - RU 비용과 top_k 설정 균형.
  - 원본 로그가 바뀔 때 stale vector를 update/delete로 관리해야 함.
  - `.env`에 API 키를 저장하고 제출물에는 포함하지 않아야 함.
- 향후 개선:
  - Agent 기반 multi-step retrieval.
  - 답변 검증 단계 추가.
  - 실제 코딩 세션 로그로 데이터셋 확장.
  - reranking 또는 hybrid search 도입.

## 부록 후보

- 실행 명령 모음.
- `describe_index_stats()` 캡처.
- lifecycle demo 실행 결과.
- top_k experiment 결과 표.
- Streamlit UI 화면 캡처.
- AI 도구 사용 내역: README/report outline 초안 작성 보조, 코드 이해/검증 보조 등 사용 범위를 정직하게 명시.
