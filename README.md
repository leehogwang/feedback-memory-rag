# Feedback Coding Agent RAG

사용자 피드백 기반 코딩 에이전트 RAG 프로젝트입니다. 과거 코딩 작업 로그와 사용자의 1-5점 평가를 Pinecone에 저장하고, 새 질문이 들어오면 관련 과거 사례를 검색해 `gpt-4.1-mini`가 출처와 함께 답변하도록 구성했습니다. 순수 LLM 답변이 과거 프로젝트 맥락을 임의로 추측하는 문제를 줄이고, 어떤 로그를 근거로 답했는지 확인할 수 있게 만드는 것이 목표입니다.

## 프로젝트 도메인과 데이터셋

데이터는 가상의 코딩 에이전트 작업 로그 300개입니다. 각 로그는 사용자 요청, 구현 요약, 설계 선택, 피드백 사유, 1-5점 점수, 프레임워크, 작업 유형, 생성일, `title`, `url`, `text` 메타데이터를 포함합니다.

네임스페이스는 코딩 작업 도메인별로 분리했습니다.

| Namespace | 역할 | 데이터 수 |
| --- | --- | ---: |
| `frontend` | UI, 반응형 화면, 접근성, todo 앱 사례 | 60 |
| `backend` | API, CRUD, 서비스 계층, 검증 로직 사례 | 60 |
| `debugging` | pytest 실패, 병목 추적, 환경 변수 진단 사례 | 60 |
| `planning` | PRD, 일정, 데모/보고서 계획 사례 | 60 |
| `ai_modeling` | RAG, top_k, Pinecone, 모델링 설계 사례 | 60 |

이 분리는 사용자가 질문 시 명시한 작업 영역에 맞춰 검색 범위를 좁히기 위한 것입니다. 예를 들어 frontend todo 질문은 `frontend` 네임스페이스에서, pytest 실패 원인 분석은 `debugging` 네임스페이스에서 검색합니다.

## 과제 요구사항 매핑

| 항목 | 구현 값 |
| --- | --- |
| Embedding model | `text-embedding-3-small` |
| Embedding dimension | `1536` |
| Chat model | `gpt-4.1-mini` |
| Pinecone metric | `cosine` |
| Namespaces | `frontend`, `backend`, `debugging`, `planning`, `ai_modeling` |
| Data size | 300 logs, namespace당 60개 |
| Batch upsert | 100 vectors per batch |
| 필수 RAG 함수 | `retrieve`, `prompt_with_context_builder`, `question_answering` |

## 임베딩, 차원, metric 선택 근거

`text-embedding-3-small`은 비용과 성능의 균형이 좋고, 과제 규모인 300개 로그 검색에는 충분합니다. 이 모델의 임베딩 차원은 1536이므로 Pinecone 인덱스도 `dimension=1536`으로 생성해야 합니다. 차원이 맞지 않으면 upsert/query 단계에서 오류가 발생합니다.

metric은 `cosine`을 사용합니다. 이 프로젝트의 검색 목표는 문서 길이나 벡터 크기 자체보다 "질문과 로그가 의미적으로 같은 방향을 가리키는가"입니다. Cosine similarity는 벡터 방향을 기준으로 의미 유사도를 비교하므로 OpenAI 임베딩 기반 텍스트 검색에 적합합니다.

Euclidean distance는 벡터 간 절대 거리를 보므로 텍스트 의미 방향보다 벡터 크기 차이에 영향을 받을 수 있습니다. Dot product는 벡터 방향과 크기를 함께 반영하므로 벡터 정규화 조건이 명확하지 않으면 큰 norm을 가진 항목이 과도하게 유리해질 수 있습니다. 이 과제에서는 안정적인 의미 검색과 설명 가능성을 우선해 `cosine`을 선택했습니다.

## 설치 및 환경 설정

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

`.env`에 다음 값을 채웁니다.

```bash
OPENAI_API_KEY=...
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=feedback-coding-agent-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

API 키는 코드에 하드코딩하지 않습니다. `.env`는 `.gitignore`에 포함되어 제출/커밋 대상이 아니며, `.env.example`만 공유합니다.

## 실행 순서

샘플 로그 300개를 생성합니다.

```bash
python scripts/generate_sample_logs.py
```

Pinecone 서버리스 인덱스를 생성하거나 기존 인덱스를 확인합니다.

```bash
python scripts/init_index.py
```

로그를 임베딩하고 네임스페이스별로 배치 upsert합니다.

```bash
python scripts/ingest_logs.py
```

데이터 수명주기(Update/Delete)와 Fetch vs Query 차이를 확인합니다. 기본 실행은 삭제 dry-run입니다.

```bash
python scripts/lifecycle_demo.py
python scripts/lifecycle_demo.py --apply-deletes
```

RAG와 Vanilla LLM 답변을 같은 질문으로 비교합니다.

```bash
python scripts/compare_rag_vanilla.py
```

`top_k` 실험 계획을 확인합니다. 기본값은 비용 보호를 위한 dry-run이며, 실제 API/Pinecone 호출은 `--run`을 붙여야 합니다.

```bash
python scripts/topk_experiment.py
python scripts/topk_experiment.py --run
```

Streamlit UI를 실행합니다.

```bash
PYTHONPATH=src streamlit run ui/streamlit_app.py
```

Streamlit 첫 탭인 `저장소 보기`에서는 시연자가 Pinecone에 어떤 로그가 저장되어 있는지 설명할 수 있습니다. 로컬 JSONL 기준 namespace별 원본 로그 수를 보여주고, `Show Pinecone Stats` 버튼으로 실제 Pinecone의 `dimension`, `metric`, 전체 벡터 수, namespace별 벡터 수를 확인합니다. `Fetch Selected Log` 버튼은 선택한 ID를 Pinecone에서 직접 가져와 `text`, `title`, `url`, `user_score` 메타데이터를 보여주므로, RAG 답변의 Sources가 저장된 metadata에서 나온다는 점을 영상에서 설명하기 좋습니다.

## 인덱스 초기화와 적재 방식

`scripts/init_index.py`는 `text-embedding-3-small`에 맞춰 `dimension=1536`, `metric=cosine` 설정의 Pinecone 인덱스를 준비합니다. 이미 같은 이름의 인덱스가 있으면 다시 만들지 않고 현재 상태를 확인합니다.

`scripts/ingest_logs.py`는 `data/raw/coding_logs.jsonl`을 읽고 각 로그의 `namespace`에 따라 Pinecone namespace를 나누어 저장합니다. 각 벡터는 `text`, `title`, `url` 메타데이터를 포함하므로 답변 생성 뒤 Sources 섹션을 실제 검색 결과에서 만들 수 있습니다.

적재는 멱등(idempotent)하게 동작합니다. 로그 ID가 `frontend-0001`처럼 안정적으로 생성되고 Pinecone `upsert`를 사용하므로 같은 스크립트를 여러 번 실행해도 같은 ID의 레코드가 갱신될 뿐 중복 레코드가 쌓이지 않습니다. 배치 크기는 과제 요구와 네트워크 호출 효율을 고려해 100개로 설정했습니다.

## RAG 3단계 함수

1. `retrieve(query, top_k, namespace)`: 질문을 임베딩하고 Pinecone에서 `include_metadata=True`로 검색한 뒤, 검색 문서와 출처를 분리합니다.
2. `prompt_with_context_builder(query, docs)`: 검색된 로그를 구분자와 함께 묶고, 모델이 주어진 컨텍스트에만 근거해 답하도록 프롬프트를 구성합니다.
3. `question_answering(prompt, sources, chat_model)`: `gpt-4.1-mini`를 `temperature=0`으로 호출하고, 코드가 검증한 `sources`만 답변 끝에 자동 첨부합니다.

## 데이터 수명주기와 비교 기능

`scripts/lifecycle_demo.py`는 특정 ID 업데이트, ID 기반 삭제, 메타데이터 필터 기반 삭제, 네임스페이스 전체 삭제를 시연합니다. 삭제 작업은 기본 dry-run이며 실제 삭제를 실행하려면 `--apply-deletes`가 필요합니다.

같은 데이터에 대해 `fetch`는 ID를 알고 있을 때 정확한 레코드를 직접 가져오는 동작이고, `query`는 질문 임베딩과 의미적으로 가까운 레코드를 검색하는 동작입니다. 데모 스크립트는 두 방식의 목적, 결과, 속도/RU(Read Unit) 관점 차이를 보고서에 설명할 수 있도록 출력합니다.

`scripts/compare_rag_vanilla.py`는 frontend todo, backend CRUD, debugging pytest, planning PRD, ai_modeling PyTorch/RAG 질문을 같은 조건에서 비교하기 위한 스크립트입니다. RAG 답변은 검색된 과거 로그와 출처가 붙고, Vanilla LLM 답변은 Pinecone 검색 없이 생성됩니다.

## Feedback Memory CLI

`feedback-memory`는 답변 생성기가 아닙니다. 이 CLI는 `gpt-4.1-mini`를 사용해 최종 답변을 생성하지 않습니다. 대신 과거에 높은 평가를 받은 코딩 작업 메모리와 피드백 맥락을 검색해서 Codex 같은 외부 코딩 에이전트가 참고할 수 있는 컨텍스트를 제공합니다.

개발 환경에서는 다음 명령으로 CLI와 테스트 의존성을 설치합니다.

```bash
pip install -e ".[dev]"
```

사용 가능한 옵션은 도움말에서 확인합니다.

```bash
feedback-memory --help
```

특정 요청에 대해 과거 고평점 메모리 컨텍스트만 조회하려면 `context` 명령을 사용합니다. `top_k=5`, `min_score=4`가 기본값이고, 네임스페이스를 생략하면 요청 문장으로 `frontend`/`backend`/`debugging`/`planning`/`ai_modeling` 중 하나를 자동 선택합니다. 콜론 엔트리포인트는 따옴표 없이 여러 단어를 넘겨도 하나의 요청으로 합칩니다.

```bash
feedback-memory:context 간단한 할 일 관리 웹앱 만들어줘
feedback-memory context 간단한 할 일 관리 웹앱 만들어줘 --namespace frontend
feedback-memory:search 간단한 할 일 관리 웹앱
```

외부 코딩 에이전트에 검색 컨텍스트를 넘겨 실행하려면 서브커맨드 없이 요청을 그대로 입력합니다. 기본 에이전트는 `codex`입니다. 이 명령은 자체적으로 답변을 생성하는 것이 아니라, 검색된 메모리 컨텍스트를 Codex에 전달하고 작업 후 1-5점 평가를 물어본 뒤 저장합니다.

```bash
feedback-memory 간단한 할 일 관리 웹앱 만들어줘
```

다른 에이전트 CLI를 쓰고 싶을 때만 `--agent-cmd`를 지정합니다.

```bash
feedback-memory 간단한 할 일 관리 웹앱 만들어줘 --agent-cmd claude
```

이미 코딩 에이전트가 작업을 끝낸 뒤 플러그인이나 hook에서 점수만 저장하려면 `remember` 명령을 사용합니다. 사용자가 이 명령을 직접 작성하는 것이 아니라, 사용자는 1-5점만 답하고 에이전트가 원래 요청과 작업 결과 텍스트를 넘깁니다. `--summary`를 생략하면 CLI가 `gpt-4.1-mini`로 작업 결과를 한 문장 요약해 저장합니다.

```bash
feedback-memory:remember \
  --prompt 간단한 할 일 관리 웹앱 만들어줘 \
  --result-text localStorage 기반 todo CRUD를 구현했다 \
  --score 5 \
  --framework react
```

저장된 네임스페이스와 메모리 상태는 `stats`로 확인합니다.

```bash
feedback-memory:stats
```

특정 ID의 메모리를 직접 확인하려면 `fetch`를 사용합니다.

```bash
feedback-memory:fetch frontend-0001
```

## Codex Plugin

이 저장소에는 repo-local Codex 플러그인도 포함되어 있습니다.

```text
plugins/feedback-memory/
  .codex-plugin/plugin.json
  skills/feedback-memory/SKILL.md
  scripts/context.sh
  scripts/remember.sh
```

플러그인 등록 정보는 `.agents/plugins/marketplace.json`에 있습니다. Codex가 이 repo-local marketplace를 읽는 환경에서는 `feedback-memory` 플러그인을 설치하거나 활성화해서 사용할 수 있습니다. 플러그인의 실제 동작은 모두 `feedback-memory` CLI를 호출하는 얇은 wrapper입니다.

작업 전 컨텍스트 검색:

```bash
plugins/feedback-memory/scripts/context.sh 간단한 할 일 관리 웹앱 만들어줘
```

작업 후 점수 저장:

```bash
plugins/feedback-memory/scripts/remember.sh \
  --prompt 간단한 할 일 관리 웹앱 만들어줘 \
  --result-text localStorage 기반 todo CRUD를 구현했다 \
  --score 5 \
  --framework react
```

Codex 안에서 이 플러그인을 사용할 때의 흐름은 `feedback-memory` 스킬이 작업 전에 `context.sh`로 과거 고평점 기억을 검색하고, 작업 완료 후 사용자에게는 1-5점만 묻는 방식입니다. 원래 요청, 작업 결과 텍스트, namespace, framework/style/task_kind 같은 저장 필드는 Codex가 현재 작업 내용을 보고 채워 `remember.sh`로 저장합니다. 저장용 summary는 사용자가 쓰는 값이 아니라 LLM이 생성합니다. namespace는 명시할 수도 있지만, 보통은 요청 문장 기반 자동 선택을 사용합니다. Claude Code 같은 다른 CLI에도 같은 원리로 hook 또는 slash command에서 두 스크립트를 호출하면 붙일 수 있습니다.

## 테스트

```bash
PYTHONPATH=src pytest -q
```
