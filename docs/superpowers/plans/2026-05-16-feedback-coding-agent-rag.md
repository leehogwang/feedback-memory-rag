# Feedback Coding Agent RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Pinecone-based citation RAG system that retrieves high-scoring past coding-agent work logs and uses them to guide new coding responses, with RAG vs Vanilla comparison evidence.

**Architecture:** Core logic lives in `src/feedback_rag/` and is called by small CLI scripts plus a Streamlit UI. Pinecone stores one serverless index with five namespaces (`frontend`, `backend`, `debugging`, `planning`, `ai_modeling`); OpenAI provides `text-embedding-3-small` embeddings and `gpt-4.1-mini` generation. Tests cover schema validation, prompt/source handling, namespace routing, batch sizing, lifecycle command construction, and comparison formatting without requiring live API keys.

**Tech Stack:** Python 3.10+, OpenAI Python SDK, Pinecone Python SDK, Streamlit, python-dotenv, pytest.

---

## File Structure

Create this project structure:

```text
.
├── README.md
├── .env.example
├── .gitignore
├── pyproject.toml
├── data/
│   ├── raw/
│   │   └── coding_logs.jsonl
│   └── processed/
│       └── manifest.json
├── docs/
│   └── report_outline.md
├── scripts/
│   ├── generate_sample_logs.py
│   ├── init_index.py
│   ├── ingest_logs.py
│   ├── lifecycle_demo.py
│   ├── compare_rag_vanilla.py
│   └── topk_experiment.py
├── src/
│   └── feedback_rag/
│       ├── __init__.py
│       ├── config.py
│       ├── constants.py
│       ├── models.py
│       ├── data_generation.py
│       ├── dataset.py
│       ├── embeddings.py
│       ├── pinecone_store.py
│       ├── namespace.py
│       ├── filters.py
│       ├── rag/
│       │   ├── __init__.py
│       │   ├── retrieve.py
│       │   ├── prompt.py
│       │   └── generate.py
│       ├── compare.py
│       ├── lifecycle.py
│       └── experiments.py
├── tests/
│   ├── test_models.py
│   ├── test_data_generation.py
│   ├── test_dataset.py
│   ├── test_filters.py
│   ├── test_namespace.py
│   ├── test_prompt.py
│   ├── test_retrieve.py
│   ├── test_generate.py
│   ├── test_compare.py
│   └── test_lifecycle.py
└── ui/
    └── streamlit_app.py
```

Responsibilities:

- `config.py`: load environment variables and fail fast when required keys are missing.
- `constants.py`: keep model names, dimension, metric, namespaces, and batch size in one place.
- `models.py`: define validated dataclasses for work logs, retrieved docs, sources, and answers.
- `data_generation.py`: generate 300 deterministic synthetic coding work logs across five namespaces.
- `dataset.py`: read/write JSONL, build embedding text, validate namespace counts, chunk batches.
- `embeddings.py`: wrap OpenAI embedding calls.
- `pinecone_store.py`: create/get Pinecone index and upsert/query/fetch/update/delete records.
- `namespace.py`: choose a namespace from user input when UI does not explicitly select one.
- `filters.py`: build Pinecone metadata filters using `$gte`, `$eq`, and `$in`.
- `rag/retrieve.py`: implement `retrieve(query, top_k, namespace) -> (docs, sources)`.
- `rag/prompt.py`: implement `prompt_with_context_builder(query, docs) -> prompt`.
- `rag/generate.py`: implement `question_answering(prompt, sources, chat_model) -> answer_with_citations`.
- `compare.py`: run RAG and Vanilla paths for the same prompt and format comparison results.
- `lifecycle.py`: demonstrate update, ID delete, filter delete, namespace delete, fetch vs query.
- `experiments.py`: run `top_k = 1, 3, 5, 10` comparison and save analysis rows.
- `scripts/`: thin command-line entrypoints.
- `ui/streamlit_app.py`: Streamlit interface for namespace/filter/top_k controls and side-by-side comparison.

## Task 1: Project Skeleton, Dependencies, and Fail-Fast Config

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `src/feedback_rag/__init__.py`
- Create: `src/feedback_rag/constants.py`
- Create: `src/feedback_rag/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Initialize git repository if needed**

Run:

```bash
git rev-parse --is-inside-work-tree || git init
```

Expected: either `true` or a message containing `Initialized empty Git repository`.

- [ ] **Step 2: Write the failing config tests**

Create `tests/test_config.py`:

```python
import os

import pytest

from feedback_rag.config import load_settings
from feedback_rag.constants import EMBEDDING_DIMENSION, EMBEDDING_MODEL, INDEX_METRIC


def test_assignment_model_constants_are_fixed():
    assert EMBEDDING_MODEL == "text-embedding-3-small"
    assert EMBEDDING_DIMENSION == 1536
    assert INDEX_METRIC == "cosine"


def test_load_settings_fails_fast_when_required_keys_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)

    with pytest.raises(RuntimeError) as exc:
        load_settings()

    message = str(exc.value)
    assert "OPENAI_API_KEY" in message
    assert "PINECONE_API_KEY" in message
    assert "PINECONE_INDEX_NAME" in message


def test_load_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "feedback-coding-agent-rag")
    monkeypatch.setenv("PINECONE_CLOUD", "aws")
    monkeypatch.setenv("PINECONE_REGION", "us-east-1")

    settings = load_settings()

    assert settings.openai_api_key == "test-openai"
    assert settings.pinecone_api_key == "test-pinecone"
    assert settings.pinecone_index_name == "feedback-coding-agent-rag"
    assert settings.pinecone_cloud == "aws"
    assert settings.pinecone_region == "us-east-1"
```

- [ ] **Step 3: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError` or import errors for `feedback_rag.config`.

- [ ] **Step 4: Add project config and constants**

Create `pyproject.toml`:

```toml
[project]
name = "feedback-coding-agent-rag"
version = "0.1.0"
description = "Citation RAG system for coding-agent feedback logs"
requires-python = ">=3.10"
dependencies = [
  "openai>=1.0.0",
  "pinecone>=5.0.0",
  "python-dotenv>=1.0.0",
  "streamlit>=1.34.0",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.0.0",
]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
```

Create `.env.example`:

```bash
OPENAI_API_KEY=your-openai-api-key
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=feedback-coding-agent-rag
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
```

Create `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
.pytest_cache/
*.pyc
data/processed/
outputs/
```

Create `src/feedback_rag/__init__.py`:

```python
"""Feedback Coding Agent RAG package."""
```

Create `src/feedback_rag/constants.py`:

```python
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
CHAT_MODEL = "gpt-4.1-mini"
INDEX_METRIC = "cosine"
BATCH_SIZE = 100

NAMESPACES = ("frontend", "backend", "debugging", "planning", "ai_modeling")
LIFECYCLE_NAMESPACE = "demo_lifecycle"
```

Create `src/feedback_rag/config.py`:

```python
from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_cloud: str
    pinecone_region: str


def load_settings() -> Settings:
    load_dotenv()
    required = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "PINECONE_API_KEY": os.getenv("PINECONE_API_KEY"),
        "PINECONE_INDEX_NAME": os.getenv("PINECONE_INDEX_NAME"),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(f"Missing required environment variables: {joined}")

    return Settings(
        openai_api_key=required["OPENAI_API_KEY"],
        pinecone_api_key=required["PINECONE_API_KEY"],
        pinecone_index_name=required["PINECONE_INDEX_NAME"],
        pinecone_cloud=os.getenv("PINECONE_CLOUD", "aws"),
        pinecone_region=os.getenv("PINECONE_REGION", "us-east-1"),
    )
```

- [ ] **Step 5: Run test to verify it passes**

Run:

```bash
PYTHONPATH=src pytest tests/test_config.py -v
```

Expected: `3 passed`.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .env.example .gitignore src/feedback_rag/__init__.py src/feedback_rag/constants.py src/feedback_rag/config.py tests/test_config.py
git commit -m "chore: add project skeleton and config"
```

## Task 2: Data Models and Metadata Schema

**Files:**
- Create: `src/feedback_rag/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: Write failing model tests**

Create `tests/test_models.py`:

```python
import pytest

from feedback_rag.models import CodingLog, RetrievedDoc, Source


def valid_log_kwargs():
    return {
        "id": "frontend-0001",
        "namespace": "frontend",
        "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
        "result_summary": "React로 할 일 목록과 필터를 구현했다.",
        "design_choices": "차분한 색상, 8px radius, 모바일 대응",
        "feedback_reason": "사용자가 화면 구성이 명확하다고 평가했다.",
        "user_score": 5,
        "framework": "react",
        "style": "minimal-dashboard",
        "task_kind": "web_app",
        "created_at": "2026-05-16",
        "title": "frontend task #001 - todo web app",
        "url": "log://frontend/frontend-0001",
    }


def test_coding_log_builds_embedding_text_and_metadata():
    log = CodingLog(**valid_log_kwargs())

    assert "사용자 요청:" in log.embedding_text()
    assert "간단한 할 일 관리 웹앱" in log.embedding_text()
    metadata = log.metadata()
    assert metadata["text"] == log.embedding_text()
    assert metadata["title"] == "frontend task #001 - todo web app"
    assert metadata["url"] == "log://frontend/frontend-0001"
    assert metadata["user_score"] == 5


def test_coding_log_rejects_invalid_namespace():
    kwargs = valid_log_kwargs()
    kwargs["namespace"] = "science"

    with pytest.raises(ValueError, match="namespace"):
        CodingLog(**kwargs)


def test_coding_log_rejects_invalid_score():
    kwargs = valid_log_kwargs()
    kwargs["user_score"] = 6

    with pytest.raises(ValueError, match="user_score"):
        CodingLog(**kwargs)


def test_source_markdown_uses_real_metadata_only():
    source = Source(title="frontend task #001", url="log://frontend/frontend-0001", score=0.91)

    assert source.to_markdown() == "- frontend task #001 (log://frontend/frontend-0001, score=0.9100)"


def test_retrieved_doc_requires_text_title_url():
    with pytest.raises(ValueError, match="metadata"):
        RetrievedDoc(id="bad", text="", title="", url="", score=0.5)
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_models.py -v
```

Expected: FAIL with import error for `feedback_rag.models`.

- [ ] **Step 3: Implement models**

Create `src/feedback_rag/models.py`:

```python
from dataclasses import dataclass
from typing import Any

from feedback_rag.constants import NAMESPACES


@dataclass(frozen=True)
class CodingLog:
    id: str
    namespace: str
    prompt: str
    result_summary: str
    design_choices: str
    feedback_reason: str
    user_score: int
    framework: str
    style: str
    task_kind: str
    created_at: str
    title: str
    url: str

    def __post_init__(self) -> None:
        if self.namespace not in NAMESPACES:
            raise ValueError(f"Invalid namespace: {self.namespace}")
        if self.user_score < 1 or self.user_score > 5:
            raise ValueError(f"user_score must be between 1 and 5: {self.user_score}")
        required = {
            "id": self.id,
            "prompt": self.prompt,
            "result_summary": self.result_summary,
            "design_choices": self.design_choices,
            "feedback_reason": self.feedback_reason,
            "title": self.title,
            "url": self.url,
        }
        empty = [name for name, value in required.items() if not value.strip()]
        if empty:
            raise ValueError(f"Empty required fields: {', '.join(empty)}")

    def embedding_text(self) -> str:
        return (
            f"사용자 요청:\n{self.prompt}\n\n"
            f"작업 결과 요약:\n{self.result_summary}\n\n"
            f"구현 선택:\n{self.design_choices}\n\n"
            f"사용자 평가:\n점수: {self.user_score}\n이유: {self.feedback_reason}"
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "text": self.embedding_text(),
            "title": self.title,
            "url": self.url,
            "task_type": self.namespace,
            "user_score": self.user_score,
            "framework": self.framework,
            "style": self.style,
            "task_kind": self.task_kind,
            "created_at": self.created_at,
        }

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "namespace": self.namespace,
            "prompt": self.prompt,
            "result_summary": self.result_summary,
            "design_choices": self.design_choices,
            "feedback_reason": self.feedback_reason,
            "user_score": self.user_score,
            "framework": self.framework,
            "style": self.style,
            "task_kind": self.task_kind,
            "created_at": self.created_at,
            "title": self.title,
            "url": self.url,
        }


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    score: float

    def to_markdown(self) -> str:
        return f"- {self.title} ({self.url}, score={self.score:.4f})"


@dataclass(frozen=True)
class RetrievedDoc:
    id: str
    text: str
    title: str
    url: str
    score: float

    def __post_init__(self) -> None:
        if not self.text or not self.title or not self.url:
            raise ValueError("Retrieved document metadata must include text, title, and url")

    def source(self) -> Source:
        return Source(title=self.title, url=self.url, score=self.score)
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_models.py -v
```

Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/models.py tests/test_models.py
git commit -m "feat: add coding log metadata schema"
```

## Task 3: Deterministic 300-Log Dataset Generator

**Files:**
- Create: `src/feedback_rag/data_generation.py`
- Create: `src/feedback_rag/dataset.py`
- Create: `scripts/generate_sample_logs.py`
- Test: `tests/test_data_generation.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: Write failing data generation tests**

Create `tests/test_data_generation.py`:

```python
from collections import Counter

from feedback_rag.constants import NAMESPACES
from feedback_rag.data_generation import generate_logs


def test_generate_logs_creates_300_balanced_logs():
    logs = generate_logs(per_namespace=60)

    assert len(logs) == 300
    counts = Counter(log.namespace for log in logs)
    assert counts == {namespace: 60 for namespace in NAMESPACES}


def test_generated_frontend_logs_include_demo_prompt_and_high_score():
    logs = generate_logs(per_namespace=60)
    matches = [
        log for log in logs
        if log.namespace == "frontend" and "할 일 관리 웹앱" in log.prompt and log.user_score == 5
    ]

    assert matches
    assert "모바일" in matches[0].design_choices
    assert matches[0].url.startswith("log://frontend/")
```

Create `tests/test_dataset.py`:

```python
from pathlib import Path

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import batch_items, load_logs_jsonl, validate_namespace_counts, write_logs_jsonl


def test_write_and_load_logs_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "coding_logs.jsonl"
    logs = generate_logs(per_namespace=2)

    write_logs_jsonl(logs, path)
    loaded = load_logs_jsonl(path)

    assert loaded == logs


def test_batch_items_uses_exact_batch_sizes():
    batches = list(batch_items(list(range(205)), batch_size=100))

    assert [len(batch) for batch in batches] == [100, 100, 5]


def test_validate_namespace_counts_requires_minimum_per_namespace():
    logs = generate_logs(per_namespace=60)

    counts = validate_namespace_counts(logs, minimum_per_namespace=60)

    assert counts["frontend"] == 60
    assert counts["ai_modeling"] == 60
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_data_generation.py tests/test_dataset.py -v
```

Expected: FAIL with import errors for `data_generation` and `dataset`.

- [ ] **Step 3: Implement dataset generator**

Create `src/feedback_rag/data_generation.py`:

```python
from feedback_rag.constants import NAMESPACES
from feedback_rag.models import CodingLog


DOMAIN_TEMPLATES = {
    "frontend": {
        "frameworks": ["react", "vue", "svelte"],
        "task_kinds": ["web_app", "dashboard", "landing_page"],
        "styles": ["minimal-dashboard", "clean-product", "dense-admin"],
        "prompts": [
            "간단한 할 일 관리 웹앱을 만들어줘",
            "카페 메뉴를 보여주는 반응형 페이지를 만들어줘",
            "매출 지표를 보여주는 대시보드를 만들어줘",
        ],
    },
    "backend": {
        "frameworks": ["fastapi", "django", "flask"],
        "task_kinds": ["crud_api", "auth_api", "batch_job"],
        "styles": ["typed-service", "layered-api", "small-module"],
        "prompts": [
            "사용자 CRUD API를 만들어줘",
            "JWT 로그인 백엔드 구조를 설계해줘",
            "CSV를 읽어 DB에 넣는 배치 작업을 만들어줘",
        ],
    },
    "debugging": {
        "frameworks": ["pytest", "node", "python"],
        "task_kinds": ["traceback_fix", "test_failure", "runtime_error"],
        "styles": ["root-cause-first", "minimal-patch", "evidence-based"],
        "prompts": [
            "pytest 실패 원인을 분석하고 고쳐줘",
            "Node 서버 실행 오류를 디버깅해줘",
            "Python traceback을 보고 원인을 찾아줘",
        ],
    },
    "planning": {
        "frameworks": ["markdown", "mermaid", "github"],
        "task_kinds": ["prd", "implementation_plan", "architecture"],
        "styles": ["rubric-first", "stepwise", "risk-aware"],
        "prompts": [
            "새 기능 PRD를 작성해줘",
            "구현 계획을 태스크 단위로 나눠줘",
            "시스템 아키텍처를 설계해줘",
        ],
    },
    "ai_modeling": {
        "frameworks": ["pytorch", "tensorflow", "sklearn"],
        "task_kinds": ["training_pipeline", "metric_analysis", "preprocessing"],
        "styles": ["experiment-tracked", "reproducible", "metric-focused"],
        "prompts": [
            "PyTorch 학습 루프를 만들어줘",
            "모델 metric 결과를 분석해줘",
            "데이터 전처리 파이프라인을 작성해줘",
        ],
    },
}


def generate_logs(per_namespace: int = 60) -> list[CodingLog]:
    logs: list[CodingLog] = []
    for namespace in NAMESPACES:
        template = DOMAIN_TEMPLATES[namespace]
        for index in range(1, per_namespace + 1):
            prompt = template["prompts"][(index - 1) % len(template["prompts"])]
            framework = template["frameworks"][(index - 1) % len(template["frameworks"])]
            task_kind = template["task_kinds"][(index - 1) % len(template["task_kinds"])]
            style = template["styles"][(index - 1) % len(template["styles"])]
            score = 5 if index % 5 in (0, 1) else 4 if index % 5 == 2 else 3 if index % 5 == 3 else 2
            log_id = f"{namespace}-{index:04d}"
            logs.append(
                CodingLog(
                    id=log_id,
                    namespace=namespace,
                    prompt=prompt,
                    result_summary=_result_summary(namespace, framework, task_kind),
                    design_choices=_design_choices(namespace, style, index),
                    feedback_reason=_feedback_reason(score, namespace),
                    user_score=score,
                    framework=framework,
                    style=style,
                    task_kind=task_kind,
                    created_at=f"2026-05-{(index % 28) + 1:02d}",
                    title=f"{namespace} task #{index:03d} - {task_kind}",
                    url=f"log://{namespace}/{log_id}",
                )
            )
    return logs


def _result_summary(namespace: str, framework: str, task_kind: str) -> str:
    return f"{namespace} 도메인의 {task_kind} 작업을 {framework} 기반으로 구현하거나 정리했다."


def _design_choices(namespace: str, style: str, index: int) -> str:
    if namespace == "frontend":
        return f"{style} 스타일, 차분한 색상, 8px 이하 radius, 상태 필터, 빈 상태 UI, 모바일 대응 #{index}"
    if namespace == "debugging":
        return f"{style} 방식, 에러 로그 우선 분석, 최소 수정, 재현 명령 포함 #{index}"
    if namespace == "ai_modeling":
        return f"{style} 방식, seed 고정, metric 기록, 학습/검증 분리 #{index}"
    return f"{style} 방식, 작은 모듈 경계, 실행 절차 명시, 검증 단계 포함 #{index}"


def _feedback_reason(score: int, namespace: str) -> str:
    if score >= 4:
        return f"사용자가 {namespace} 작업 결과의 구조와 설명이 선호에 잘 맞는다고 평가했다."
    return f"사용자가 {namespace} 작업 결과에 일부 누락과 설명 부족이 있다고 평가했다."
```

- [ ] **Step 4: Implement JSONL dataset helpers and script**

Create `src/feedback_rag/dataset.py`:

```python
import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TypeVar

from feedback_rag.constants import NAMESPACES
from feedback_rag.models import CodingLog

T = TypeVar("T")


def write_logs_jsonl(logs: Sequence[CodingLog], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for log in logs:
            file.write(json.dumps(log.to_json_dict(), ensure_ascii=False) + "\n")


def load_logs_jsonl(path: Path) -> list[CodingLog]:
    logs: list[CodingLog] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                logs.append(CodingLog(**json.loads(line)))
    return logs


def batch_items(items: Sequence[T], batch_size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start:start + batch_size])


def validate_namespace_counts(logs: Iterable[CodingLog], minimum_per_namespace: int) -> dict[str, int]:
    counts = Counter(log.namespace for log in logs)
    missing = [namespace for namespace in NAMESPACES if counts[namespace] < minimum_per_namespace]
    if missing:
        raise ValueError(f"Not enough logs for namespaces: {', '.join(missing)}")
    return dict(counts)
```

Create `scripts/generate_sample_logs.py`:

```python
from pathlib import Path

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import validate_namespace_counts, write_logs_jsonl


def main() -> None:
    logs = generate_logs(per_namespace=60)
    validate_namespace_counts(logs, minimum_per_namespace=60)
    path = Path("data/raw/coding_logs.jsonl")
    write_logs_jsonl(logs, path)
    print(f"Wrote {len(logs)} logs to {path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests and generate dataset**

Run:

```bash
PYTHONPATH=src pytest tests/test_data_generation.py tests/test_dataset.py -v
PYTHONPATH=src python scripts/generate_sample_logs.py
wc -l data/raw/coding_logs.jsonl
```

Expected: tests pass, script prints `Wrote 300 logs`, and `wc -l` prints `300 data/raw/coding_logs.jsonl`.

- [ ] **Step 6: Commit**

```bash
git add src/feedback_rag/data_generation.py src/feedback_rag/dataset.py scripts/generate_sample_logs.py tests/test_data_generation.py tests/test_dataset.py data/raw/coding_logs.jsonl
git commit -m "feat: generate balanced coding feedback dataset"
```

## Task 4: Metadata Filters and Namespace Routing

**Files:**
- Create: `src/feedback_rag/filters.py`
- Create: `src/feedback_rag/namespace.py`
- Test: `tests/test_filters.py`
- Test: `tests/test_namespace.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_filters.py`:

```python
from feedback_rag.filters import build_metadata_filter


def test_build_metadata_filter_uses_required_pinecone_operators():
    result = build_metadata_filter(
        min_score=4,
        framework="react",
        task_kinds=["web_app", "dashboard"],
        created_after="2026-01-01",
    )

    assert result == {
        "user_score": {"$gte": 4},
        "framework": {"$eq": "react"},
        "task_kind": {"$in": ["web_app", "dashboard"]},
        "created_at": {"$gte": "2026-01-01"},
    }


def test_build_metadata_filter_omits_empty_values():
    result = build_metadata_filter(min_score=0, framework="", task_kinds=[], created_after="")

    assert result == {}
```

Create `tests/test_namespace.py`:

```python
from feedback_rag.namespace import choose_namespace


def test_choose_namespace_for_frontend_prompt():
    assert choose_namespace("간단한 할 일 관리 웹앱을 만들어줘") == "frontend"


def test_choose_namespace_for_ai_modeling_prompt():
    assert choose_namespace("PyTorch 학습 루프와 metric 분석 코드를 만들어줘") == "ai_modeling"


def test_choose_namespace_defaults_to_planning_for_unclear_prompt():
    assert choose_namespace("이 프로젝트 어떻게 하면 좋을까") == "planning"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_filters.py tests/test_namespace.py -v
```

Expected: FAIL with import errors for `filters` and `namespace`.

- [ ] **Step 3: Implement filters and namespace routing**

Create `src/feedback_rag/filters.py`:

```python
from typing import Any


def build_metadata_filter(
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> dict[str, Any]:
    pinecone_filter: dict[str, Any] = {}
    if min_score > 0:
        pinecone_filter["user_score"] = {"$gte": min_score}
    if framework:
        pinecone_filter["framework"] = {"$eq": framework}
    if task_kinds:
        pinecone_filter["task_kind"] = {"$in": task_kinds}
    if created_after:
        pinecone_filter["created_at"] = {"$gte": created_after}
    return pinecone_filter
```

Create `src/feedback_rag/namespace.py`:

```python
from feedback_rag.constants import NAMESPACES

KEYWORDS = {
    "frontend": ("웹", "화면", "ui", "react", "페이지", "대시보드", "할 일"),
    "backend": ("api", "서버", "db", "database", "fastapi", "인증", "crud"),
    "debugging": ("오류", "에러", "traceback", "실패", "디버깅", "안돼", "왜"),
    "planning": ("계획", "설계", "prd", "문서", "어떻게", "구조"),
    "ai_modeling": ("pytorch", "학습", "모델", "metric", "전처리", "딥러닝", "머신러닝"),
}


def choose_namespace(prompt: str) -> str:
    lowered = prompt.lower()
    scores = {
        namespace: sum(1 for keyword in keywords if keyword in lowered)
        for namespace, keywords in KEYWORDS.items()
    }
    best_namespace = max(NAMESPACES, key=lambda namespace: scores[namespace])
    if scores[best_namespace] == 0:
        return "planning"
    return best_namespace
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_filters.py tests/test_namespace.py -v
```

Expected: `5 passed`.

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/filters.py src/feedback_rag/namespace.py tests/test_filters.py tests/test_namespace.py
git commit -m "feat: add metadata filters and namespace routing"
```

## Task 5: OpenAI Embeddings and Pinecone Store

**Files:**
- Create: `src/feedback_rag/embeddings.py`
- Create: `src/feedback_rag/pinecone_store.py`
- Create: `scripts/init_index.py`
- Create: `scripts/ingest_logs.py`
- Test: `tests/test_embeddings.py`
- Test: `tests/test_pinecone_store.py`

- [ ] **Step 1: Write failing tests with fakes**

Create `tests/test_embeddings.py`:

```python
from feedback_rag.embeddings import embed_texts


class FakeEmbeddingItem:
    def __init__(self, embedding):
        self.embedding = embedding


class FakeEmbeddingResponse:
    def __init__(self):
        self.data = [FakeEmbeddingItem([0.1, 0.2]), FakeEmbeddingItem([0.3, 0.4])]


class FakeEmbeddings:
    def create(self, model, input):
        assert model == "text-embedding-3-small"
        assert input == ["alpha", "beta"]
        return FakeEmbeddingResponse()


class FakeClient:
    embeddings = FakeEmbeddings()


def test_embed_texts_returns_embeddings_in_order():
    assert embed_texts(FakeClient(), ["alpha", "beta"]) == [[0.1, 0.2], [0.3, 0.4]]
```

Create `tests/test_pinecone_store.py`:

```python
from feedback_rag.models import CodingLog
from feedback_rag.pinecone_store import build_vectors, group_vectors_by_namespace


def test_build_vectors_uses_stable_id_values_metadata():
    log = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        result_summary="React 앱을 구현했다.",
        design_choices="모바일 대응",
        feedback_reason="좋은 구성",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )

    vectors = build_vectors([log], [[0.1, 0.2, 0.3]])

    assert vectors[0]["id"] == "frontend-0001"
    assert vectors[0]["values"] == [0.1, 0.2, 0.3]
    assert vectors[0]["metadata"]["title"] == "frontend task #001"
    assert vectors[0]["metadata"]["text"].startswith("사용자 요청:")


def test_group_vectors_by_namespace_keeps_records_separate():
    log_a = CodingLog(
        id="frontend-0001",
        namespace="frontend",
        prompt="웹앱",
        result_summary="프론트 구현",
        design_choices="모바일",
        feedback_reason="좋음",
        user_score=5,
        framework="react",
        style="minimal-dashboard",
        task_kind="web_app",
        created_at="2026-05-16",
        title="frontend task #001",
        url="log://frontend/frontend-0001",
    )
    log_b = CodingLog(
        id="backend-0001",
        namespace="backend",
        prompt="API",
        result_summary="API 구현",
        design_choices="계층 분리",
        feedback_reason="좋음",
        user_score=4,
        framework="fastapi",
        style="layered-api",
        task_kind="crud_api",
        created_at="2026-05-16",
        title="backend task #001",
        url="log://backend/backend-0001",
    )

    grouped = group_vectors_by_namespace([log_a, log_b], [[0.1], [0.2]])

    assert set(grouped) == {"frontend", "backend"}
    assert grouped["frontend"][0]["id"] == "frontend-0001"
    assert grouped["backend"][0]["id"] == "backend-0001"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_embeddings.py tests/test_pinecone_store.py -v
```

Expected: FAIL with import errors.

- [ ] **Step 3: Implement embeddings and Pinecone store**

Create `src/feedback_rag/embeddings.py`:

```python
from typing import Protocol

from feedback_rag.constants import EMBEDDING_MODEL


class EmbeddingClient(Protocol):
    embeddings: object


def embed_texts(client: EmbeddingClient, texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]
```

Create `src/feedback_rag/pinecone_store.py`:

```python
from collections import defaultdict
from typing import Any

from pinecone import Pinecone, ServerlessSpec

from feedback_rag.config import Settings
from feedback_rag.constants import BATCH_SIZE, EMBEDDING_DIMENSION, INDEX_METRIC
from feedback_rag.dataset import batch_items
from feedback_rag.models import CodingLog


def create_pinecone_client(settings: Settings) -> Pinecone:
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index(client: Pinecone, settings: Settings) -> None:
    existing = {index["name"] for index in client.list_indexes()}
    if settings.pinecone_index_name in existing:
        return
    client.create_index(
        name=settings.pinecone_index_name,
        dimension=EMBEDDING_DIMENSION,
        metric=INDEX_METRIC,
        spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
    )


def get_index(client: Pinecone, settings: Settings):
    return client.Index(settings.pinecone_index_name)


def build_vectors(logs: list[CodingLog], embeddings: list[list[float]]) -> list[dict[str, Any]]:
    if len(logs) != len(embeddings):
        raise ValueError("logs and embeddings must have the same length")
    return [
        {"id": log.id, "values": embedding, "metadata": log.metadata()}
        for log, embedding in zip(logs, embeddings)
    ]


def group_vectors_by_namespace(logs: list[CodingLog], embeddings: list[list[float]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    vectors = build_vectors(logs, embeddings)
    for log, vector in zip(logs, vectors):
        grouped[log.namespace].append(vector)
    return dict(grouped)


def upsert_grouped_vectors(index, grouped_vectors: dict[str, list[dict[str, Any]]]) -> int:
    total = 0
    for namespace, vectors in grouped_vectors.items():
        for batch in batch_items(vectors, BATCH_SIZE):
            index.upsert(vectors=batch, namespace=namespace)
            total += len(batch)
    return total
```

Create `scripts/init_index.py`:

```python
from feedback_rag.config import load_settings
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index


def main() -> None:
    settings = load_settings()
    client = create_pinecone_client(settings)
    ensure_index(client, settings)
    print(f"Index ready: {settings.pinecone_index_name}")


if __name__ == "__main__":
    main()
```

Create `scripts/ingest_logs.py`:

```python
from pathlib import Path

from openai import OpenAI

from feedback_rag.config import load_settings
from feedback_rag.dataset import load_logs_jsonl, validate_namespace_counts
from feedback_rag.embeddings import embed_texts
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index, group_vectors_by_namespace, upsert_grouped_vectors


def main() -> None:
    settings = load_settings()
    logs = load_logs_jsonl(Path("data/raw/coding_logs.jsonl"))
    validate_namespace_counts(logs, minimum_per_namespace=60)

    openai_client = OpenAI(api_key=settings.openai_api_key)
    embeddings = embed_texts(openai_client, [log.embedding_text() for log in logs])

    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    index = get_index(pinecone_client, settings)
    total = upsert_grouped_vectors(index, group_vectors_by_namespace(logs, embeddings))
    print(f"Upserted {total} vectors into {settings.pinecone_index_name}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run unit tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_embeddings.py tests/test_pinecone_store.py -v
```

Expected: `3 passed`.

- [ ] **Step 5: Run live ingestion only after `.env` is configured**

Run:

```bash
PYTHONPATH=src python scripts/init_index.py
PYTHONPATH=src python scripts/ingest_logs.py
```

Expected: `Index ready: feedback-coding-agent-rag` and `Upserted 300 vectors into feedback-coding-agent-rag`.

- [ ] **Step 6: Commit**

```bash
git add src/feedback_rag/embeddings.py src/feedback_rag/pinecone_store.py scripts/init_index.py scripts/ingest_logs.py tests/test_embeddings.py tests/test_pinecone_store.py
git commit -m "feat: add embedding and pinecone ingestion"
```

## Task 6: RAG Retrieve, Prompt Builder, and Citation Generation

**Files:**
- Create: `src/feedback_rag/rag/__init__.py`
- Create: `src/feedback_rag/rag/retrieve.py`
- Create: `src/feedback_rag/rag/prompt.py`
- Create: `src/feedback_rag/rag/generate.py`
- Test: `tests/test_retrieve.py`
- Test: `tests/test_prompt.py`
- Test: `tests/test_generate.py`

- [ ] **Step 1: Write failing RAG tests**

Create `tests/test_retrieve.py`:

```python
from feedback_rag.rag.retrieve import docs_and_sources_from_matches


class FakeMatch:
    def __init__(self):
        self.id = "frontend-0001"
        self.score = 0.95
        self.metadata = {
            "text": "사용자 요청:\n간단한 할 일 관리 웹앱",
            "title": "frontend task #001",
            "url": "log://frontend/frontend-0001",
        }


def test_docs_and_sources_from_matches_extracts_real_metadata():
    docs, sources = docs_and_sources_from_matches([FakeMatch()])

    assert docs[0].id == "frontend-0001"
    assert docs[0].text.startswith("사용자 요청")
    assert sources[0].title == "frontend task #001"
    assert sources[0].url == "log://frontend/frontend-0001"
```

Create `tests/test_prompt.py`:

```python
from feedback_rag.models import RetrievedDoc
from feedback_rag.rag.prompt import prompt_with_context_builder


def test_prompt_builder_includes_query_context_and_grounding_rule():
    docs = [
        RetrievedDoc(
            id="frontend-0001",
            text="사용자 요청:\n간단한 할 일 관리 웹앱\n\n구현 선택:\n상태 필터와 모바일 대응",
            title="frontend task #001",
            url="log://frontend/frontend-0001",
            score=0.95,
        )
    ]

    prompt = prompt_with_context_builder("간단한 할 일 관리 웹앱을 만들어줘", docs)

    assert "검색된 과거 작업 로그" in prompt
    assert "간단한 할 일 관리 웹앱을 만들어줘" in prompt
    assert "상태 필터와 모바일 대응" in prompt
    assert "근거에 없는 과거 사례를 만들지 마세요" in prompt
```

Create `tests/test_generate.py`:

```python
from feedback_rag.models import Source
from feedback_rag.rag.generate import append_sources


def test_append_sources_uses_code_supplied_sources():
    answer = append_sources(
        "RAG 답변입니다.",
        [Source(title="frontend task #001", url="log://frontend/frontend-0001", score=0.95)],
    )

    assert answer.endswith("- frontend task #001 (log://frontend/frontend-0001, score=0.9500)")
    assert "Sources" in answer
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_retrieve.py tests/test_prompt.py tests/test_generate.py -v
```

Expected: FAIL with import errors.

- [ ] **Step 3: Implement retrieve**

Create `src/feedback_rag/rag/__init__.py`:

```python
"""RAG pipeline modules."""
```

Create `src/feedback_rag/rag/retrieve.py`:

```python
from typing import Any

from feedback_rag.embeddings import embed_texts
from feedback_rag.filters import build_metadata_filter
from feedback_rag.models import RetrievedDoc, Source


def docs_and_sources_from_matches(matches: list[Any]) -> tuple[list[RetrievedDoc], list[Source]]:
    docs: list[RetrievedDoc] = []
    for match in matches:
        metadata = match.metadata or {}
        docs.append(
            RetrievedDoc(
                id=match.id,
                text=metadata.get("text", ""),
                title=metadata.get("title", ""),
                url=metadata.get("url", ""),
                score=float(match.score),
            )
        )
    return docs, [doc.source() for doc in docs]


def retrieve(
    query: str,
    top_k: int,
    namespace: str,
    openai_client=None,
    pinecone_index=None,
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> tuple[list[RetrievedDoc], list[Source]]:
    if openai_client is None or pinecone_index is None:
        from openai import OpenAI

        from feedback_rag.config import load_settings
        from feedback_rag.pinecone_store import create_pinecone_client, get_index

        settings = load_settings()
        openai_client = openai_client or OpenAI(api_key=settings.openai_api_key)
        if pinecone_index is None:
            pinecone_client = create_pinecone_client(settings)
            pinecone_index = get_index(pinecone_client, settings)

    query_embedding = embed_texts(openai_client, [query])[0]
    response = pinecone_index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        filter=build_metadata_filter(
            min_score=min_score,
            framework=framework,
            task_kinds=task_kinds,
            created_after=created_after,
        ),
    )
    return docs_and_sources_from_matches(list(response.matches))
```

- [ ] **Step 4: Implement prompt and generation**

Create `src/feedback_rag/rag/prompt.py`:

```python
from feedback_rag.models import RetrievedDoc


def prompt_with_context_builder(query: str, docs: list[RetrievedDoc]) -> str:
    if not docs:
        raise RuntimeError("No retrieved documents available for RAG prompt")

    context = "\n\n---\n\n".join(
        f"[{index}] {doc.title}\nURL: {doc.url}\nScore: {doc.score:.4f}\n{doc.text}"
        for index, doc in enumerate(docs, start=1)
    )
    return (
        "당신은 과거 코딩 에이전트 작업 로그를 근거로 새 작업 지침을 만드는 RAG assistant입니다.\n"
        "검색된 과거 작업 로그에 근거해 사용자가 좋아했던 구현 스타일, 기능 범위, 설명 방식을 반영하세요.\n"
        "근거에 없는 과거 사례를 만들지 마세요. 출처 표시는 코드가 별도로 붙입니다.\n\n"
        f"사용자 새 요청:\n{query}\n\n"
        f"검색된 과거 작업 로그:\n{context}\n\n"
        "답변에는 새 작업에서 반영할 구체적 방향과 이유를 한국어로 설명하세요."
    )
```

Create `src/feedback_rag/rag/generate.py`:

```python
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.models import Source


def append_sources(answer: str, sources: list[Source]) -> str:
    source_lines = "\n".join(source.to_markdown() for source in sources)
    return f"{answer.rstrip()}\n\nSources\n{source_lines}"


def question_answering(prompt: str, sources: list[Source], chat_model: str = CHAT_MODEL, openai_client=None) -> str:
    if openai_client is None:
        raise RuntimeError("openai_client is required")
    response = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": "주어진 컨텍스트에 기반해 답하는 출처 추적 RAG assistant입니다."},
            {"role": "user", "content": prompt},
        ],
    )
    answer = response.choices[0].message.content or ""
    return append_sources(answer, sources)
```

- [ ] **Step 5: Run RAG tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_retrieve.py tests/test_prompt.py tests/test_generate.py -v
```

Expected: `3 passed`.

- [ ] **Step 6: Commit**

```bash
git add src/feedback_rag/rag tests/test_retrieve.py tests/test_prompt.py tests/test_generate.py
git commit -m "feat: add modular rag pipeline"
```

## Task 7: Lifecycle Demo and Fetch vs Query

**Files:**
- Create: `src/feedback_rag/lifecycle.py`
- Create: `scripts/lifecycle_demo.py`
- Test: `tests/test_lifecycle.py`

- [ ] **Step 1: Write failing lifecycle tests**

Create `tests/test_lifecycle.py`:

```python
from feedback_rag.lifecycle import build_lifecycle_demo_record, run_delete_examples


class FakeIndex:
    def __init__(self):
        self.calls = []

    def delete(self, **kwargs):
        self.calls.append(("delete", kwargs))


def test_build_lifecycle_demo_record_uses_demo_namespace():
    namespace, vector = build_lifecycle_demo_record([0.1, 0.2, 0.3])

    assert namespace == "demo_lifecycle"
    assert vector["id"] == "demo-lifecycle-0001"
    assert vector["metadata"]["title"] == "lifecycle demo task"


def test_run_delete_examples_uses_three_delete_modes():
    index = FakeIndex()

    run_delete_examples(index)

    assert ("delete", {"ids": ["demo-lifecycle-0001"], "namespace": "demo_lifecycle"}) in index.calls
    assert ("delete", {"filter": {"user_score": {"$lt": 2}}, "namespace": "demo_lifecycle"}) in index.calls
    assert ("delete", {"delete_all": True, "namespace": "demo_lifecycle"}) in index.calls
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_lifecycle.py -v
```

Expected: FAIL with import error for `feedback_rag.lifecycle`.

- [ ] **Step 3: Implement lifecycle helpers and script**

Create `src/feedback_rag/lifecycle.py`:

```python
from time import perf_counter
from typing import Any

from feedback_rag.constants import LIFECYCLE_NAMESPACE


def build_lifecycle_demo_record(embedding: list[float]) -> tuple[str, dict[str, Any]]:
    return LIFECYCLE_NAMESPACE, {
        "id": "demo-lifecycle-0001",
        "values": embedding,
        "metadata": {
            "text": "사용자 요청:\n수명주기 데모용 로그\n\n작업 결과 요약:\nupdate/delete/fetch/query 시연용 레코드",
            "title": "lifecycle demo task",
            "url": "log://demo_lifecycle/demo-lifecycle-0001",
            "task_type": "debugging",
            "user_score": 1,
            "framework": "python",
            "style": "demo",
            "task_kind": "lifecycle",
            "created_at": "2026-05-16",
        },
    }


def run_update_example(index, embedding: list[float]) -> None:
    namespace, vector = build_lifecycle_demo_record(embedding)
    index.upsert(vectors=[vector], namespace=namespace)
    index.update(
        id="demo-lifecycle-0001",
        namespace=namespace,
        set_metadata={"user_score": 5, "feedback_reason": "업데이트 시연으로 5점 변경"},
    )


def run_delete_examples(index) -> None:
    index.delete(ids=["demo-lifecycle-0001"], namespace=LIFECYCLE_NAMESPACE)
    index.delete(filter={"user_score": {"$lt": 2}}, namespace=LIFECYCLE_NAMESPACE)
    index.delete(delete_all=True, namespace=LIFECYCLE_NAMESPACE)


def compare_fetch_query(index, query_vector: list[float]) -> dict[str, Any]:
    fetch_start = perf_counter()
    fetch_result = index.fetch(ids=["demo-lifecycle-0001"], namespace=LIFECYCLE_NAMESPACE)
    fetch_seconds = perf_counter() - fetch_start

    query_start = perf_counter()
    query_result = index.query(
        vector=query_vector,
        top_k=1,
        namespace=LIFECYCLE_NAMESPACE,
        include_metadata=True,
    )
    query_seconds = perf_counter() - query_start

    return {
        "fetch_seconds": fetch_seconds,
        "query_seconds": query_seconds,
        "fetch_result": fetch_result,
        "query_result": query_result,
    }
```

Create `scripts/lifecycle_demo.py`:

```python
from openai import OpenAI

from feedback_rag.config import load_settings
from feedback_rag.embeddings import embed_texts
from feedback_rag.lifecycle import compare_fetch_query, run_delete_examples, run_update_example
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index


def main() -> None:
    settings = load_settings()
    openai_client = OpenAI(api_key=settings.openai_api_key)
    embedding = embed_texts(openai_client, ["수명주기 데모용 로그"])[0]

    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    index = get_index(pinecone_client, settings)

    run_update_example(index, embedding)
    comparison = compare_fetch_query(index, embedding)
    print(f"fetch_seconds={comparison['fetch_seconds']:.6f}")
    print(f"query_seconds={comparison['query_seconds']:.6f}")
    run_delete_examples(index)
    print("Lifecycle demo completed in demo_lifecycle namespace")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and live lifecycle demo**

Run:

```bash
PYTHONPATH=src pytest tests/test_lifecycle.py -v
PYTHONPATH=src python scripts/lifecycle_demo.py
```

Expected: tests pass, script prints `Lifecycle demo completed in demo_lifecycle namespace`.

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/lifecycle.py scripts/lifecycle_demo.py tests/test_lifecycle.py
git commit -m "feat: add pinecone lifecycle demo"
```

## Task 8: RAG vs Vanilla Comparison

**Files:**
- Create: `src/feedback_rag/compare.py`
- Create: `scripts/compare_rag_vanilla.py`
- Test: `tests/test_compare.py`

- [ ] **Step 1: Write failing comparison tests**

Create `tests/test_compare.py`:

```python
from feedback_rag.compare import ComparisonResult, format_comparison_markdown


def test_format_comparison_markdown_contains_both_paths_and_sources():
    result = ComparisonResult(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        rag_answer="RAG 답변\n\nSources\n- frontend task #001 (log://frontend/frontend-0001, score=0.9500)",
        vanilla_answer="Vanilla 답변",
    )

    markdown = format_comparison_markdown(result)

    assert "## Prompt" in markdown
    assert "## RAG Answer" in markdown
    assert "## Vanilla Answer" in markdown
    assert "log://frontend/frontend-0001" in markdown
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_compare.py -v
```

Expected: FAIL with import error for `feedback_rag.compare`.

- [ ] **Step 3: Implement comparison module and script**

Create `src/feedback_rag/compare.py`:

```python
from dataclasses import dataclass

from feedback_rag.rag.generate import question_answering
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import retrieve


@dataclass(frozen=True)
class ComparisonResult:
    prompt: str
    namespace: str
    rag_answer: str
    vanilla_answer: str


def vanilla_answer(prompt: str, openai_client, chat_model: str) -> str:
    response = openai_client.chat.completions.create(
        model=chat_model,
        temperature=0,
        messages=[
            {"role": "system", "content": "사용자 요청에 직접 답하는 코딩 assistant입니다."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""


def run_comparison(
    prompt: str,
    namespace: str,
    top_k: int,
    openai_client,
    pinecone_index,
    chat_model: str,
    min_score: int = 4,
) -> ComparisonResult:
    docs, sources = retrieve(
        query=prompt,
        top_k=top_k,
        namespace=namespace,
        openai_client=openai_client,
        pinecone_index=pinecone_index,
        min_score=min_score,
    )
    rag_prompt = prompt_with_context_builder(prompt, docs)
    rag_answer = question_answering(rag_prompt, sources, chat_model=chat_model, openai_client=openai_client)
    direct_answer = vanilla_answer(prompt, openai_client=openai_client, chat_model=chat_model)
    return ComparisonResult(prompt=prompt, namespace=namespace, rag_answer=rag_answer, vanilla_answer=direct_answer)


def format_comparison_markdown(result: ComparisonResult) -> str:
    return (
        f"## Prompt\n\n{result.prompt}\n\n"
        f"## Namespace\n\n{result.namespace}\n\n"
        f"## RAG Answer\n\n{result.rag_answer}\n\n"
        f"## Vanilla Answer\n\n{result.vanilla_answer}\n"
    )
```

Create `scripts/compare_rag_vanilla.py`:

```python
from pathlib import Path

from openai import OpenAI

from feedback_rag.compare import format_comparison_markdown, run_comparison
from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.namespace import choose_namespace
from feedback_rag.pinecone_store import create_pinecone_client, get_index


PROMPTS = [
    "간단한 할 일 관리 웹앱을 만들어줘",
    "사용자 CRUD API를 만들어줘",
    "pytest 실패 원인을 분석하고 고쳐줘",
    "새 기능 PRD를 작성해줘",
    "PyTorch 학습 루프를 만들어줘",
]


def main() -> None:
    settings = load_settings()
    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    index = get_index(pinecone_client, settings)
    output_dir = Path("outputs/comparisons")
    output_dir.mkdir(parents=True, exist_ok=True)

    for number, prompt in enumerate(PROMPTS, start=1):
        namespace = choose_namespace(prompt)
        result = run_comparison(
            prompt=prompt,
            namespace=namespace,
            top_k=5,
            openai_client=openai_client,
            pinecone_index=index,
            chat_model=CHAT_MODEL,
            min_score=4,
        )
        output_path = output_dir / f"comparison_{number:02d}_{namespace}.md"
        output_path.write_text(format_comparison_markdown(result), encoding="utf-8")
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test and live comparison**

Run:

```bash
PYTHONPATH=src pytest tests/test_compare.py -v
PYTHONPATH=src python scripts/compare_rag_vanilla.py
ls outputs/comparisons
```

Expected: test passes, script writes five markdown files.

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/compare.py scripts/compare_rag_vanilla.py tests/test_compare.py
git commit -m "feat: add rag versus vanilla comparison"
```

## Task 9: top_k Experiment

**Files:**
- Create: `src/feedback_rag/experiments.py`
- Create: `scripts/topk_experiment.py`
- Test: `tests/test_experiments.py`

- [ ] **Step 1: Write failing experiment test**

Create `tests/test_experiments.py`:

```python
from feedback_rag.experiments import build_topk_rows


def test_build_topk_rows_records_all_requested_values():
    rows = build_topk_rows(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        topk_values=[1, 3, 5, 10],
        answer_lengths={1: 100, 3: 180, 5: 210, 10: 260},
    )

    assert [row["top_k"] for row in rows] == [1, 3, 5, 10]
    assert rows[0]["namespace"] == "frontend"
    assert rows[3]["answer_length"] == 260
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_experiments.py -v
```

Expected: FAIL with import error for `feedback_rag.experiments`.

- [ ] **Step 3: Implement experiment helpers and script**

Create `src/feedback_rag/experiments.py`:

```python
import csv
from pathlib import Path
from typing import Iterable


def build_topk_rows(
    prompt: str,
    namespace: str,
    topk_values: Iterable[int],
    answer_lengths: dict[int, int],
) -> list[dict[str, str | int]]:
    return [
        {
            "prompt": prompt,
            "namespace": namespace,
            "top_k": top_k,
            "answer_length": answer_lengths[top_k],
        }
        for top_k in topk_values
    ]


def write_rows_csv(rows: list[dict[str, str | int]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["prompt", "namespace", "top_k", "answer_length"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
```

Create `scripts/topk_experiment.py`:

```python
from pathlib import Path

from openai import OpenAI

from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.experiments import build_topk_rows, write_rows_csv
from feedback_rag.pinecone_store import create_pinecone_client, get_index
from feedback_rag.rag.generate import question_answering
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import retrieve


def main() -> None:
    prompt = "간단한 할 일 관리 웹앱을 만들어줘"
    namespace = "frontend"
    topk_values = [1, 3, 5, 10]

    settings = load_settings()
    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    index = get_index(pinecone_client, settings)

    answer_lengths: dict[int, int] = {}
    for top_k in topk_values:
        docs, sources = retrieve(prompt, top_k, namespace, openai_client, index, min_score=4)
        prompt_with_context = prompt_with_context_builder(prompt, docs)
        answer = question_answering(prompt_with_context, sources, chat_model=CHAT_MODEL, openai_client=openai_client)
        answer_lengths[top_k] = len(answer)
        Path(f"outputs/topk/topk_{top_k}.md").parent.mkdir(parents=True, exist_ok=True)
        Path(f"outputs/topk/topk_{top_k}.md").write_text(answer, encoding="utf-8")

    rows = build_topk_rows(prompt, namespace, topk_values, answer_lengths)
    write_rows_csv(rows, Path("outputs/topk/topk_summary.csv"))
    print("Wrote outputs/topk/topk_summary.csv")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests and live experiment**

Run:

```bash
PYTHONPATH=src pytest tests/test_experiments.py -v
PYTHONPATH=src python scripts/topk_experiment.py
```

Expected: test passes, script writes `outputs/topk/topk_summary.csv`.

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/experiments.py scripts/topk_experiment.py tests/test_experiments.py
git commit -m "feat: add top k experiment"
```

## Task 10: Streamlit UI

**Files:**
- Create: `ui/streamlit_app.py`

- [ ] **Step 1: Create Streamlit app**

Create `ui/streamlit_app.py`:

```python
import streamlit as st
from openai import OpenAI

from feedback_rag.compare import run_comparison
from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL, NAMESPACES
from feedback_rag.pinecone_store import create_pinecone_client, get_index


@st.cache_resource
def clients():
    settings = load_settings()
    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    index = get_index(pinecone_client, settings)
    return openai_client, index


st.set_page_config(page_title="Feedback Coding Agent RAG", layout="wide")
st.title("Feedback Coding Agent RAG")

prompt = st.text_area("Prompt", value="간단한 할 일 관리 웹앱을 만들어줘", height=120)
namespace = st.selectbox("Namespace", NAMESPACES, index=0)
top_k = st.slider("top_k", min_value=1, max_value=10, value=5)
min_score = st.slider("minimum user_score", min_value=1, max_value=5, value=4)

if st.button("Compare RAG vs Vanilla", type="primary"):
    openai_client, index = clients()
    result = run_comparison(
        prompt=prompt,
        namespace=namespace,
        top_k=top_k,
        openai_client=openai_client,
        pinecone_index=index,
        chat_model=CHAT_MODEL,
        min_score=min_score,
    )
    left, right = st.columns(2)
    with left:
        st.subheader("RAG")
        st.markdown(result.rag_answer)
    with right:
        st.subheader("Vanilla")
        st.markdown(result.vanilla_answer)
```

- [ ] **Step 2: Run UI smoke check**

Run:

```bash
PYTHONPATH=src streamlit run ui/streamlit_app.py --server.port 8501
```

Expected: Streamlit starts and prints a local URL. Open it and verify the page shows prompt input, namespace select, top_k slider, minimum score slider, and comparison button.

- [ ] **Step 3: Commit**

```bash
git add ui/streamlit_app.py
git commit -m "feat: add streamlit comparison ui"
```

## Task 11: README and Report Outline

**Files:**
- Create: `README.md`
- Create: `docs/report_outline.md`

- [ ] **Step 1: Create README**

Create `README.md`:

```markdown
# Feedback Coding Agent RAG

사용자 피드백 기반 코딩 에이전트 RAG 시스템입니다. 과거 코딩 작업 로그와 1~5점 만족도를 Pinecone에 저장하고, 새 요청이 들어오면 같은 작업 도메인의 고평점 사례를 검색해 새 답변에 반영합니다.

## 과제 요구사항 대응

- Embedding model: `text-embedding-3-small`
- Dimension: `1536`
- Chat model: `gpt-4.1-mini`
- Pinecone metric: `cosine`
- Namespaces: `frontend`, `backend`, `debugging`, `planning`, `ai_modeling`
- Data size: 300 coding work logs, 60 per namespace
- Batch upsert: 100 vectors per batch
- Required RAG functions:
  - `retrieve(query, top_k, namespace)`
  - `prompt_with_context_builder(query, docs)`
  - `question_answering(prompt, sources, chat_model)`

## 왜 cosine metric인가

OpenAI 임베딩은 텍스트 의미를 벡터 방향으로 표현하므로 의미 유사도 비교에는 cosine이 가장 직관적입니다. Euclidean은 벡터 크기 차이까지 거리로 반영해 의미 유사도 설명이 약하고, dot product는 벡터 크기와 정규화 조건의 영향을 더 크게 받습니다. 이 프로젝트는 과거 작업 로그와 새 프롬프트의 의미적 유사도를 비교하므로 cosine을 사용합니다.

## 설치

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

`.env`에 OpenAI와 Pinecone API 키를 입력합니다.

## 데이터 생성

```bash
PYTHONPATH=src python scripts/generate_sample_logs.py
```

## Pinecone 인덱스 초기화와 적재

```bash
PYTHONPATH=src python scripts/init_index.py
PYTHONPATH=src python scripts/ingest_logs.py
```

## 데이터 수명주기 시연

```bash
PYTHONPATH=src python scripts/lifecycle_demo.py
```

## RAG vs Vanilla 비교

```bash
PYTHONPATH=src python scripts/compare_rag_vanilla.py
```

## top_k 실험

```bash
PYTHONPATH=src python scripts/topk_experiment.py
```

## UI 실행

```bash
PYTHONPATH=src streamlit run ui/streamlit_app.py
```

## API 키 보안

`.env`는 `.gitignore`에 포함되어 있으며 제출물에 포함하지 않습니다. 제출 시 `.env.example`만 포함합니다.
```

- [ ] **Step 2: Create report outline**

Create `docs/report_outline.md`:

```markdown
# 보고서 작성 개요

## 1. 서론

- 순수 LLM은 세션마다 결과가 달라지고 출처가 없다.
- 코딩 에이전트 작업에서는 사용자가 좋아했던 구현 스타일과 기능 범위를 재사용하는 것이 중요하다.
- 본 프로젝트는 과거 코딩 작업 로그와 사용자 점수를 RAG 지식베이스로 저장해 새 요청에 활용한다.

## 2. 배경 지식

- Pinecone index와 namespace
- Fetch와 Query의 차이
- RU 비용 모델
- cosine, euclidean, dot product 비교
- RAG의 Retrieve, Augment, Generate 흐름

## 3. 시스템 설계

- 데이터 적재 파이프라인
- 쿼리 시점 RAG 파이프라인
- namespace 설계: frontend, backend, debugging, planning, ai_modeling
- metadata 스키마: text, title, url, user_score, framework, style, task_kind, created_at

## 4. 구현 상세

- 300개 로그 생성
- text-embedding-3-small과 dimension 1536
- cosine metric 선택 근거
- 100개 단위 batch upsert
- retrieve, prompt_with_context_builder, question_answering 책임 경계
- update/delete/fetch/query 구현
- metadata filter, Streamlit UI, top_k 실험

## 5. 결과 및 분석

| 질문 | Namespace | RAG 특징 | Vanilla 특징 | 분석 |
| --- | --- | --- | --- | --- |
| 간단한 할 일 관리 웹앱을 만들어줘 | frontend | Sources 기반 선호 반영 | 일반적 결과 | RAG가 과거 5점 스타일을 더 잘 반영 |
| 사용자 CRUD API를 만들어줘 | backend | 과거 API 구조 반영 | 일반적 설명 | 계층 구조 일관성 비교 |
| pytest 실패 원인을 분석하고 고쳐줘 | debugging | 원인 우선 분석 | 일반 수정 제안 | 디버깅 흐름 비교 |
| 새 기능 PRD를 작성해줘 | planning | 평가 기준 중심 | 일반 PRD | 과제형 구조 비교 |
| PyTorch 학습 루프를 만들어줘 | ai_modeling | seed/metric/split 반영 | 기본 학습 루프 | 실험 재현성 비교 |

## 6. 고찰

- 검색이 실패하면 RAG 답변도 약해진다.
- 가상 로그 품질이 검색 품질을 결정한다.
- 점수는 선호 신호지만 품질의 절대 지표는 아니다.
- 향후 실제 코딩 에이전트 로그 자동 수집과 사용자별 personalization으로 확장할 수 있다.
```

- [ ] **Step 3: Commit**

```bash
git add README.md docs/report_outline.md
git commit -m "docs: add usage guide and report outline"
```

## Task 12: Final Verification

**Files:**
- Read: all project files

- [ ] **Step 1: Run all unit tests**

Run:

```bash
PYTHONPATH=src pytest -v
```

Expected: all tests pass.

- [ ] **Step 2: Run assignment smoke commands**

Run:

```bash
PYTHONPATH=src python scripts/generate_sample_logs.py
wc -l data/raw/coding_logs.jsonl
PYTHONPATH=src python scripts/init_index.py
PYTHONPATH=src python scripts/ingest_logs.py
PYTHONPATH=src python scripts/lifecycle_demo.py
PYTHONPATH=src python scripts/compare_rag_vanilla.py
PYTHONPATH=src python scripts/topk_experiment.py
```

Expected:

- dataset line count is 300
- index init succeeds
- ingestion prints 300 upserted vectors
- lifecycle demo completes in `demo_lifecycle`
- five comparison markdown files exist under `outputs/comparisons`
- `outputs/topk/topk_summary.csv` exists

- [ ] **Step 3: Run source safety checks**

Run:

```bash
git status --short
git ls-files | rg '^\.env$' && exit 1 || true
rg -n "sk-[A-Za-z0-9]|PINECONE_API_KEY=.*[A-Za-z0-9]{10}" .
```

Expected:

- `.env` is not tracked
- no API keys are found in tracked files

- [ ] **Step 4: Record demo evidence**

Run:

```bash
find outputs -maxdepth 3 -type f | sort
```

Expected: comparison and top_k output files are listed. Use these files as report and video evidence.

- [ ] **Step 5: Commit final verification docs if any files changed**

```bash
git add README.md docs/report_outline.md outputs/comparisons outputs/topk
git commit -m "docs: add comparison evidence outputs"
```

If `outputs/` should not be committed for submission, keep the command out of the final repository and include the files in the LMS zip separately.

## Self-Review Checklist

- Spec coverage:
  - 300+ chunks: Task 3 generates 300 logs and validates 60 per namespace.
  - Pinecone dimension/metric/model: Task 1 constants and Task 5 index setup.
  - Batch upsert: Task 5 `upsert_grouped_vectors` uses `BATCH_SIZE = 100`.
  - Metadata `text`, `title`, `url`: Task 2 model and Task 5 vector construction.
  - Namespaces: Task 1 constants, Task 3 balanced dataset, Task 4 routing.
  - Update/Delete/Fetch/Query: Task 7 lifecycle demo.
  - RAG functions: Task 6 implements retrieve, prompt builder, and question answering.
  - RAG vs Vanilla: Task 8 comparison script and Task 10 UI.
  - Extensions: Task 4 metadata filters, Task 9 top_k experiment, Task 10 Streamlit UI.
  - README/report support: Task 11.
- Placeholder scan: no planned code uses vague replacement text in implementation steps.
- Type consistency: `CodingLog`, `RetrievedDoc`, `Source`, `ComparisonResult`, and function names match across tasks.
