# Feedback Memory CLI and Plugin Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a standalone, plugin-ready feedback memory CLI that retrieves high-scoring past coding-task memories before an agent run, asks the user for a 1-5 score after the run, and stores the result in Pinecone without using `gpt-4.1-mini` for answer generation.

**Architecture:** Keep the existing assignment RAG chatbot intact. Add a new `feedback_rag.memory` core that only retrieves/formats/stores memory, a `feedback_rag.agent_adapter` layer that can wrap Codex/other CLIs, and a `feedback_rag.cli` entrypoint for standalone use. Codex/Claude/AgentForge integrations should call the same core functions rather than duplicating Pinecone/OpenAI logic.

**Tech Stack:** Python 3.10+, existing OpenAI embeddings, Pinecone, `argparse`, `subprocess`, existing `CodingLog`/`RetrievedDoc` models, pytest.

---

## Scope

This plan implements the first product-grade slice:

- Retrieve memory context from Pinecone using existing embeddings and `retrieve()`.
- Format retrieved memories as an agent prompt block.
- Run an external coding agent command with that context prepended to the user request.
- Ask the user for a 1-5 score after the agent command exits.
- Store the request/result/score as a new Pinecone memory.
- Expose pure adapter functions so future Codex/Claude/AgentForge plugins can reuse the same core.

This plan intentionally does not implement:

- A new LLM answer generator.
- `gpt-4.1-mini` calls.
- Worker/Evaluator loops from AgentForge.
- Destructive lifecycle delete commands.
- Provider-specific Claude/Codex plugin packaging.

## File Structure

- Create: `src/feedback_rag/memory.py`
  - Core memory retrieval, context formatting, new feedback log construction, and Pinecone upsert.
- Create: `src/feedback_rag/agent_adapter.py`
  - Builds the final agent prompt, runs an external agent command through `subprocess`, and records feedback through the memory core.
- Create: `src/feedback_rag/cli.py`
  - Standalone commands: `context`, `search`, `fetch`, `stats`, `run`.
- Modify: `pyproject.toml`
  - Add console script `feedback-memory = feedback_rag.cli:main`.
- Modify: `README.md`
  - Add a short “Feedback Memory CLI” section with usage examples.
- Test: `tests/test_memory.py`
  - Unit tests for formatting, namespace routing, memory log construction, and upsert behavior.
- Test: `tests/test_agent_adapter.py`
  - Unit tests for prompt construction, subprocess invocation, score validation, and save behavior.
- Test: `tests/test_cli.py`
  - Unit tests for CLI argument parsing and output using fake core functions.

---

### Task 1: Memory Context Formatting

**Files:**
- Create: `src/feedback_rag/memory.py`
- Test: `tests/test_memory.py`

- [ ] **Step 1: Write failing tests for context formatting**

Add this file:

```python
# tests/test_memory.py
from feedback_rag.memory import format_memory_context
from feedback_rag.models import RetrievedDoc


def test_format_memory_context_includes_only_retrieved_metadata():
    docs = [
        RetrievedDoc(
            id="frontend-0001",
            text=(
                "사용자 요청:\n간단한 할 일 관리 웹앱을 만들어줘\n\n"
                "작업 결과 요약:\n컴포넌트 상태를 분리했다.\n\n"
                "구현 선택:\n모바일 우선 레이아웃\n\n"
                "사용자 평가:\n점수: 5\n이유: 사용자가 구조를 좋아했다."
            ),
            title="frontend feedback log #001",
            url="log://frontend/frontend-0001",
            score=0.91,
        )
    ]

    context = format_memory_context(
        user_prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        docs=docs,
    )

    assert "[Feedback Memory Context]" in context
    assert "Namespace: frontend" in context
    assert "frontend-0001" in context
    assert "frontend feedback log #001" in context
    assert "score=0.9100" in context
    assert "사용자가 구조를 좋아했다." in context
    assert "아래 기억은 과거 사용자가 평가한 작업 로그" in context


def test_format_memory_context_returns_clear_empty_context():
    context = format_memory_context(
        user_prompt="새로운 작업",
        namespace="debugging",
        docs=[],
    )

    assert "[Feedback Memory Context]" in context
    assert "검색된 고평가 기억이 없습니다." in context
    assert "Namespace: debugging" in context
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'feedback_rag.memory'
```

- [ ] **Step 3: Implement context formatting**

Create `src/feedback_rag/memory.py`:

```python
from __future__ import annotations

from collections.abc import Sequence

from feedback_rag.models import RetrievedDoc


def format_memory_context(user_prompt: str, namespace: str, docs: Sequence[RetrievedDoc]) -> str:
    if not user_prompt.strip():
        raise ValueError("user_prompt is required")
    if not namespace.strip():
        raise ValueError("namespace is required")

    lines = [
        "[Feedback Memory Context]",
        f"User request: {user_prompt}",
        f"Namespace: {namespace}",
        "",
        "아래 기억은 과거 사용자가 평가한 작업 로그입니다.",
        "실제 코딩 답변은 만들지 말고, 다음 작업 방향을 정할 때 참고하세요.",
        "",
    ]
    if not docs:
        lines.append("검색된 고평가 기억이 없습니다.")
        return "\n".join(lines)

    for index, doc in enumerate(docs, start=1):
        preview = doc.text.strip()
        if len(preview) > 900:
            preview = preview[:900].rstrip() + "..."
        lines.extend(
            [
                f"{index}. {doc.title}",
                f"- id: {doc.id}",
                f"- url: {doc.url}",
                f"- similarity_score: score={doc.score:.4f}",
                "- stored_feedback:",
                preview,
                "",
            ]
        )
    return "\n".join(lines).rstrip()
```

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py -q
```

Expected:

```text
2 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/memory.py tests/test_memory.py
git commit -m "feat: add feedback memory context formatting"
```

---

### Task 2: Retrieve Memory Context Without Chat Completion

**Files:**
- Modify: `src/feedback_rag/memory.py`
- Test: `tests/test_memory.py`

- [ ] **Step 1: Write failing tests for retrieval wrapper**

Append to `tests/test_memory.py`:

```python
import feedback_rag.memory as memory


class FakeDoc:
    def __init__(self, id_, title):
        self.id = id_
        self.title = title
        self.url = f"log://frontend/{id_}"
        self.text = "사용자 평가:\n점수: 5\n이유: 좋은 구조"
        self.score = 0.88


def test_retrieve_memory_context_uses_existing_retrieve_and_formats(monkeypatch):
    calls = []

    def fake_retrieve(query, top_k, namespace, min_score=4, **kwargs):
        calls.append(
            {
                "query": query,
                "top_k": top_k,
                "namespace": namespace,
                "min_score": min_score,
                "kwargs": kwargs,
            }
        )
        return [FakeDoc("frontend-0001", "frontend feedback log #001")], []

    monkeypatch.setattr(memory, "retrieve", fake_retrieve)

    context = memory.retrieve_memory_context(
        user_prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        top_k=3,
        min_score=5,
        framework="react",
    )

    assert calls == [
        {
            "query": "간단한 할 일 관리 웹앱을 만들어줘",
            "top_k": 3,
            "namespace": "frontend",
            "min_score": 5,
            "kwargs": {"framework": "react", "task_kinds": None, "created_after": ""},
        }
    ]
    assert "frontend-0001" in context
    assert "gpt-4.1-mini" not in context
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py::test_retrieve_memory_context_uses_existing_retrieve_and_formats -q
```

Expected:

```text
AttributeError: module 'feedback_rag.memory' has no attribute 'retrieve_memory_context'
```

- [ ] **Step 3: Implement retrieval wrapper**

Add to `src/feedback_rag/memory.py`:

```python
from feedback_rag.rag.retrieve import retrieve


def retrieve_memory_context(
    user_prompt: str,
    namespace: str,
    top_k: int = 5,
    min_score: int = 4,
    framework: str = "",
    task_kinds: list[str] | None = None,
    created_after: str = "",
) -> str:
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
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py -q
```

Expected:

```text
3 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/memory.py tests/test_memory.py
git commit -m "feat: retrieve feedback memory context"
```

---

### Task 3: Remember Feedback Into Pinecone

**Files:**
- Modify: `src/feedback_rag/memory.py`
- Test: `tests/test_memory.py`

- [ ] **Step 1: Write failing tests for log construction and upsert**

Append to `tests/test_memory.py`:

```python
from feedback_rag.memory import build_feedback_log, remember_feedback


def test_build_feedback_log_validates_score_and_generates_metadata():
    log = build_feedback_log(
        user_prompt="사용자 CRUD API를 만들어줘",
        result_summary="FastAPI 라우터와 서비스 계층을 분리했다.",
        user_score=5,
        namespace="backend",
        feedback_reason="구조가 명확해서 좋았다.",
        design_choices="라우터는 얇게 두고 비즈니스 로직은 서비스에 배치했다.",
        framework="fastapi",
        task_kind="crud_api",
        log_id="backend-manual-0001",
        created_at="2026-05-17",
    )

    assert log.id == "backend-manual-0001"
    assert log.namespace == "backend"
    assert log.user_score == 5
    assert log.metadata()["title"] == "backend feedback memory backend-manual-0001"
    assert log.metadata()["url"] == "memory://backend/backend-manual-0001"


class FakeEmbeddings:
    def create(self, **kwargs):
        return type("Response", (), {"data": [type("Item", (), {"embedding": [0.1, 0.2, 0.3]})()]})()


class FakeOpenAIClient:
    def __init__(self):
        self.embeddings = FakeEmbeddings()


class FakeIndex:
    def __init__(self):
        self.upsert_calls = []

    def upsert(self, vectors, namespace):
        self.upsert_calls.append({"vectors": vectors, "namespace": namespace})


def test_remember_feedback_embeds_and_upserts_single_memory():
    index = FakeIndex()

    log = remember_feedback(
        user_prompt="pytest 실패 원인을 분석해줘",
        result_summary="실패 재현 명령과 traceback 기준으로 원인을 좁혔다.",
        user_score=4,
        namespace="debugging",
        feedback_reason="진단이 정확했다.",
        design_choices="먼저 재현하고 로그를 확인했다.",
        framework="pytest",
        task_kind="debugging",
        openai_client=FakeOpenAIClient(),
        pinecone_index=index,
        log_id="debugging-manual-0001",
        created_at="2026-05-17",
    )

    assert log.id == "debugging-manual-0001"
    assert index.upsert_calls[0]["namespace"] == "debugging"
    vector = index.upsert_calls[0]["vectors"][0]
    assert vector["id"] == "debugging-manual-0001"
    assert vector["values"] == [0.1, 0.2, 0.3]
    assert vector["metadata"]["user_score"] == 4
    assert vector["metadata"]["title"] == "debugging feedback memory debugging-manual-0001"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py::test_build_feedback_log_validates_score_and_generates_metadata tests/test_memory.py::test_remember_feedback_embeds_and_upserts_single_memory -q
```

Expected:

```text
ImportError: cannot import name 'build_feedback_log'
```

- [ ] **Step 3: Implement feedback log construction and upsert**

Append to `src/feedback_rag/memory.py`:

```python
from datetime import date
from uuid import uuid4

from feedback_rag.config import load_settings
from feedback_rag.embeddings import embed_texts
from feedback_rag.models import CodingLog
from feedback_rag.namespace import choose_namespace
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index


def _default_log_id(namespace: str) -> str:
    return f"{namespace}-memory-{date.today().strftime('%Y%m%d')}-{uuid4().hex[:8]}"


def build_feedback_log(
    user_prompt: str,
    result_summary: str,
    user_score: int,
    namespace: str | None = None,
    feedback_reason: str = "사용자가 작업 후 점수로 평가했다.",
    design_choices: str = "코딩 에이전트가 작업 중 선택한 구현 방향을 저장했다.",
    framework: str = "agent-cli",
    task_kind: str = "coding_task",
    style: str = "feedback-memory",
    log_id: str | None = None,
    created_at: str | None = None,
) -> CodingLog:
    resolved_namespace = namespace or choose_namespace(user_prompt)
    resolved_id = log_id or _default_log_id(resolved_namespace)
    resolved_created_at = created_at or date.today().isoformat()
    return CodingLog(
        id=resolved_id,
        namespace=resolved_namespace,
        prompt=user_prompt,
        result_summary=result_summary,
        design_choices=design_choices,
        feedback_reason=feedback_reason,
        user_score=user_score,
        framework=framework,
        style=style,
        task_kind=task_kind,
        created_at=resolved_created_at,
        title=f"{resolved_namespace} feedback memory {resolved_id}",
        url=f"memory://{resolved_namespace}/{resolved_id}",
    )


def _lazy_clients():
    settings = load_settings()
    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    return openai_client, get_index(pinecone_client, settings)


def remember_feedback(
    user_prompt: str,
    result_summary: str,
    user_score: int,
    namespace: str | None = None,
    feedback_reason: str = "사용자가 작업 후 점수로 평가했다.",
    design_choices: str = "코딩 에이전트가 작업 중 선택한 구현 방향을 저장했다.",
    framework: str = "agent-cli",
    task_kind: str = "coding_task",
    openai_client=None,
    pinecone_index=None,
    log_id: str | None = None,
    created_at: str | None = None,
) -> CodingLog:
    if openai_client is None or pinecone_index is None:
        lazy_openai, lazy_index = _lazy_clients()
        openai_client = openai_client or lazy_openai
        pinecone_index = pinecone_index or lazy_index

    log = build_feedback_log(
        user_prompt=user_prompt,
        result_summary=result_summary,
        user_score=user_score,
        namespace=namespace,
        feedback_reason=feedback_reason,
        design_choices=design_choices,
        framework=framework,
        task_kind=task_kind,
        log_id=log_id,
        created_at=created_at,
    )
    embedding = embed_texts(openai_client, [log.embedding_text()])[0]
    pinecone_index.upsert(
        vectors=[{"id": log.id, "values": embedding, "metadata": log.metadata()}],
        namespace=log.namespace,
    )
    return log
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_memory.py -q
```

Expected:

```text
5 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/memory.py tests/test_memory.py
git commit -m "feat: store scored feedback memories"
```

---

### Task 4: Plugin-Ready Agent Adapter

**Files:**
- Create: `src/feedback_rag/agent_adapter.py`
- Test: `tests/test_agent_adapter.py`

- [ ] **Step 1: Write failing adapter tests**

Create `tests/test_agent_adapter.py`:

```python
import subprocess

import pytest

from feedback_rag.agent_adapter import (
    AgentRunResult,
    build_agent_prompt,
    parse_user_score,
    run_agent_command,
)


def test_build_agent_prompt_prepends_memory_context():
    prompt = build_agent_prompt(
        memory_context="[Feedback Memory Context]\n- 좋은 사례",
        user_prompt="간단한 할 일 관리 웹앱을 만들어줘",
    )

    assert prompt.startswith("[Feedback Memory Context]")
    assert "사용자 요청:" in prompt
    assert prompt.rstrip().endswith("간단한 할 일 관리 웹앱을 만들어줘")


def test_parse_user_score_accepts_skip_and_1_to_5():
    assert parse_user_score("skip") is None
    assert parse_user_score(" 5 ") == 5
    assert parse_user_score("1") == 1


def test_parse_user_score_rejects_invalid_values():
    with pytest.raises(ValueError, match="score must be 1-5 or skip"):
        parse_user_score("6")
    with pytest.raises(ValueError, match="score must be 1-5 or skip"):
        parse_user_score("bad")


def test_run_agent_command_passes_prompt_to_subprocess(monkeypatch):
    calls = []

    def fake_run(command, input, text, capture_output, check):
        calls.append(
            {
                "command": command,
                "input": input,
                "text": text,
                "capture_output": capture_output,
                "check": check,
            }
        )
        return subprocess.CompletedProcess(command, 0, stdout="changed files", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    result = run_agent_command(["codex"], "작업 프롬프트")

    assert result == AgentRunResult(exit_code=0, stdout="changed files", stderr="")
    assert calls == [
        {
            "command": ["codex"],
            "input": "작업 프롬프트",
            "text": True,
            "capture_output": True,
            "check": False,
        }
    ]
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_agent_adapter.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'feedback_rag.agent_adapter'
```

- [ ] **Step 3: Implement adapter**

Create `src/feedback_rag/agent_adapter.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
import subprocess


@dataclass(frozen=True)
class AgentRunResult:
    exit_code: int
    stdout: str
    stderr: str


def build_agent_prompt(memory_context: str, user_prompt: str) -> str:
    if not user_prompt.strip():
        raise ValueError("user_prompt is required")
    return (
        f"{memory_context.strip()}\n\n"
        "위 Feedback Memory Context는 과거 사용자가 점수로 평가한 작업 기억입니다.\n"
        "답변을 만들 때 그대로 복사하지 말고, 사용자가 좋아한 방향을 참고하세요.\n\n"
        f"사용자 요청:\n{user_prompt.strip()}\n"
    )


def parse_user_score(raw_score: str) -> int | None:
    value = raw_score.strip().lower()
    if value in {"skip", "s", ""}:
        return None
    try:
        score = int(value)
    except ValueError as exc:
        raise ValueError("score must be 1-5 or skip") from exc
    if score < 1 or score > 5:
        raise ValueError("score must be 1-5 or skip")
    return score


def run_agent_command(command: list[str], prompt: str) -> AgentRunResult:
    if not command:
        raise ValueError("agent command is required")
    completed = subprocess.run(
        command,
        input=prompt,
        text=True,
        capture_output=True,
        check=False,
    )
    return AgentRunResult(
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
    )
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_agent_adapter.py -q
```

Expected:

```text
4 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/agent_adapter.py tests/test_agent_adapter.py
git commit -m "feat: add plugin-ready agent adapter"
```

---

### Task 5: CLI Commands

**Files:**
- Create: `src/feedback_rag/cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI tests**

Create `tests/test_cli.py`:

```python
import subprocess

import feedback_rag.cli as cli


def test_context_command_prints_memory_context(monkeypatch, capsys):
    monkeypatch.setattr(cli, "retrieve_memory_context", lambda **kwargs: "MEMORY BLOCK")

    exit_code = cli.main(["context", "간단한 할 일 관리 웹앱", "--namespace", "frontend", "--top-k", "3"])

    assert exit_code == 0
    assert "MEMORY BLOCK" in capsys.readouterr().out


def test_search_command_is_alias_for_context(monkeypatch, capsys):
    monkeypatch.setattr(cli, "retrieve_memory_context", lambda **kwargs: "SEARCH BLOCK")

    exit_code = cli.main(["search", "pytest 실패", "--namespace", "debugging"])

    assert exit_code == 0
    assert "SEARCH BLOCK" in capsys.readouterr().out


def test_run_command_invokes_agent_and_saves_score(monkeypatch, capsys):
    calls = []

    monkeypatch.setattr(cli, "retrieve_memory_context", lambda **kwargs: "MEMORY")
    monkeypatch.setattr(cli, "build_agent_prompt", lambda memory_context, user_prompt: f"{memory_context}\n{user_prompt}")
    monkeypatch.setattr(
        cli,
        "run_agent_command",
        lambda command, prompt: cli.AgentRunResult(exit_code=0, stdout="agent output", stderr=""),
    )
    monkeypatch.setattr(cli, "input", lambda prompt: "5")

    def fake_remember_feedback(**kwargs):
        calls.append(kwargs)
        return type("Log", (), {"id": "frontend-memory-0001", "namespace": "frontend"})()

    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)

    exit_code = cli.main(
        [
            "run",
            "간단한 할 일 관리 웹앱",
            "--namespace",
            "frontend",
            "--agent-cmd",
            "codex",
        ]
    )

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "agent output" in out
    assert "frontend-memory-0001" in out
    assert calls[0]["user_score"] == 5
    assert calls[0]["namespace"] == "frontend"


def test_run_command_does_not_save_when_user_skips(monkeypatch):
    monkeypatch.setattr(cli, "retrieve_memory_context", lambda **kwargs: "MEMORY")
    monkeypatch.setattr(cli, "build_agent_prompt", lambda memory_context, user_prompt: f"{memory_context}\n{user_prompt}")
    monkeypatch.setattr(
        cli,
        "run_agent_command",
        lambda command, prompt: cli.AgentRunResult(exit_code=0, stdout="agent output", stderr=""),
    )
    monkeypatch.setattr(cli, "input", lambda prompt: "skip")
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: (_ for _ in ()).throw(AssertionError("should not save")))

    exit_code = cli.main(["run", "간단한 할 일 관리 웹앱", "--namespace", "frontend", "--agent-cmd", "codex"])

    assert exit_code == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py -q
```

Expected:

```text
ModuleNotFoundError: No module named 'feedback_rag.cli'
```

- [ ] **Step 3: Implement CLI**

Create `src/feedback_rag/cli.py`:

```python
from __future__ import annotations

import argparse
import sys

from feedback_rag.agent_adapter import (
    AgentRunResult,
    build_agent_prompt,
    parse_user_score,
    run_agent_command,
)
from feedback_rag.memory import remember_feedback, retrieve_memory_context


def _context_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt")
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=int, default=4)
    parser.add_argument("--framework", default="")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="feedback-memory")
    subparsers = parser.add_subparsers(dest="command", required=True)

    context_parser = subparsers.add_parser("context", help="Print memory context for an agent prompt.")
    _context_args(context_parser)

    search_parser = subparsers.add_parser("search", help="Alias for context.")
    _context_args(search_parser)

    run_parser = subparsers.add_parser("run", help="Run an external agent with memory context and save score.")
    _context_args(run_parser)
    run_parser.add_argument("--agent-cmd", nargs="+", required=True)

    return parser


def _print_context(args: argparse.Namespace) -> int:
    context = retrieve_memory_context(
        user_prompt=args.prompt,
        namespace=args.namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    print(context)
    return 0


def _run_with_memory(args: argparse.Namespace) -> int:
    context = retrieve_memory_context(
        user_prompt=args.prompt,
        namespace=args.namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    agent_prompt = build_agent_prompt(context, args.prompt)
    result = run_agent_command(args.agent_cmd, agent_prompt)
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="" if result.stderr.endswith("\n") else "\n")

    raw_score = input("작업 결과를 1-5점으로 평가하세요. 저장하지 않으려면 skip: ")
    score = parse_user_score(raw_score)
    if score is None:
        print("[Memory] 저장을 건너뛰었습니다.")
        return result.exit_code

    summary = result.stdout.strip() or "에이전트 실행 결과가 표준 출력에 남지 않았습니다."
    log = remember_feedback(
        user_prompt=args.prompt,
        result_summary=summary[:1200],
        user_score=score,
        namespace=args.namespace,
        feedback_reason=f"사용자가 CLI 실행 후 {score}점으로 평가했다.",
        design_choices="Feedback Memory CLI가 과거 기억을 검색한 뒤 외부 코딩 에이전트에 프롬프트를 전달했다.",
        framework="agent-cli",
        task_kind="coding_task",
    )
    print(f"[Memory] 저장 완료: {log.namespace}/{log.id}")
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"context", "search"}:
        return _print_context(args)
    if args.command == "run":
        return _run_with_memory(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Add console script**

Modify `pyproject.toml` by adding this block after `[project.optional-dependencies]`:

```toml
[project.scripts]
feedback-memory = "feedback_rag.cli:main"
```

- [ ] **Step 5: Run CLI tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py -q
```

Expected:

```text
4 passed
```

- [ ] **Step 6: Run install smoke test**

Run:

```bash
pip install -e ".[dev]"
feedback-memory --help
```

Expected output contains:

```text
usage: feedback-memory
```

- [ ] **Step 7: Commit**

```bash
git add src/feedback_rag/cli.py tests/test_cli.py pyproject.toml
git commit -m "feat: add feedback memory cli"
```

---

### Task 6: Stats and Fetch Commands

**Files:**
- Modify: `src/feedback_rag/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests for stats and fetch**

Append to `tests/test_cli.py`:

```python
def test_stats_command_prints_summary(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: type("Settings", (), {"pinecone_index_name": "feedback-rag"})())
    monkeypatch.setattr(cli, "create_pinecone_client", lambda settings: object())
    monkeypatch.setattr(cli, "get_index", lambda client, settings: type("Index", (), {"describe_index_stats": lambda self: "stats"})())
    monkeypatch.setattr(cli, "describe_index_summary", lambda stats: ({"total_vector_count": 300}, [{"namespace": "frontend", "pinecone_vectors": 60}]))

    exit_code = cli.main(["stats"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "total_vector_count: 300" in out
    assert "frontend: 60" in out


def test_fetch_command_prints_metadata(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: type("Settings", (), {"pinecone_index_name": "feedback-rag"})())
    monkeypatch.setattr(cli, "create_pinecone_client", lambda settings: object())
    monkeypatch.setattr(cli, "get_index", lambda client, settings: object())
    monkeypatch.setattr(
        cli,
        "fetch_log_metadata",
        lambda index, namespace, log_id: {
            "title": "frontend feedback log #001",
            "url": "log://frontend/frontend-0001",
            "user_score": 5,
            "text": "사용자 요청:\n간단한 할 일 관리 웹앱",
        },
    )

    exit_code = cli.main(["fetch", "frontend-0001", "--namespace", "frontend"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "frontend feedback log #001" in out
    assert "log://frontend/frontend-0001" in out
    assert "사용자 요청:" in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py::test_stats_command_prints_summary tests/test_cli.py::test_fetch_command_prints_metadata -q
```

Expected:

```text
SystemExit: 2
```

- [ ] **Step 3: Implement stats/fetch imports and commands**

Modify imports in `src/feedback_rag/cli.py`:

```python
from feedback_rag.config import load_settings
from feedback_rag.pinecone_store import create_pinecone_client, get_index
from feedback_rag.repository_view import describe_index_summary, fetch_log_metadata
```

Add to `build_parser()` before `return parser`:

```python
    subparsers.add_parser("stats", help="Print Pinecone memory store stats.")

    fetch_parser = subparsers.add_parser("fetch", help="Fetch one memory by Pinecone ID.")
    fetch_parser.add_argument("log_id")
    fetch_parser.add_argument("--namespace", required=True)
```

Add helper functions:

```python
def _index_from_settings():
    settings = load_settings()
    client = create_pinecone_client(settings)
    return get_index(client, settings)


def _print_stats() -> int:
    index = _index_from_settings()
    summary, namespace_rows = describe_index_summary(index.describe_index_stats())
    for key, value in summary.items():
        print(f"{key}: {value}")
    for row in namespace_rows:
        print(f"{row['namespace']}: {row['pinecone_vectors']}")
    return 0


def _print_fetch(args: argparse.Namespace) -> int:
    index = _index_from_settings()
    metadata = fetch_log_metadata(index, namespace=args.namespace, log_id=args.log_id)
    print(f"title: {metadata.get('title')}")
    print(f"url: {metadata.get('url')}")
    print(f"user_score: {metadata.get('user_score')}")
    print("text:")
    print(metadata["text"])
    return 0
```

Extend `main()`:

```python
    if args.command == "stats":
        return _print_stats()
    if args.command == "fetch":
        return _print_fetch(args)
```

- [ ] **Step 4: Run tests**

Run:

```bash
PYTHONPATH=src pytest tests/test_cli.py -q
```

Expected:

```text
6 passed
```

- [ ] **Step 5: Commit**

```bash
git add src/feedback_rag/cli.py tests/test_cli.py
git commit -m "feat: add memory stats and fetch commands"
```

---

### Task 7: Documentation and Final Verification

**Files:**
- Modify: `README.md`
- Optional modify: `docs/final_report/feedback_coding_agent_rag_report.docx` only if this CLI is included in the assignment demo/report.

- [ ] **Step 1: Add README usage section**

Add this section before `## 테스트` in `README.md`:

```markdown
## Feedback Memory CLI

`feedback-memory`는 답변 생성기가 아니라 코딩 에이전트용 기억 검색/저장 도구입니다. `gpt-4.1-mini`로 답변을 만들지 않고, 과거 고평가 로그를 검색해 Codex 같은 외부 코딩 에이전트 프롬프트 앞에 붙입니다.

설치 후 도움말을 확인합니다.

```bash
pip install -e ".[dev]"
feedback-memory --help
```

현재 요청에 붙일 memory context만 출력합니다.

```bash
feedback-memory context "간단한 할 일 관리 웹앱 만들어줘" --namespace frontend --top-k 5 --min-score 4
```

Codex 같은 외부 CLI에 memory context를 주입하고, 실행 후 1-5점 평가를 받아 Pinecone에 저장합니다.

```bash
feedback-memory run "간단한 할 일 관리 웹앱 만들어줘" --namespace frontend --agent-cmd codex
```

저장소 상태와 개별 memory를 확인합니다.

```bash
feedback-memory stats
feedback-memory fetch frontend-0001 --namespace frontend
```
```

- [ ] **Step 2: Run full verification**

Run:

```bash
PYTHONPATH=src pytest -q
python -m compileall -q src scripts ui tests
feedback-memory --help
feedback-memory context "간단한 할 일 관리 웹앱 만들어줘" --namespace frontend --top-k 1 --min-score 4
feedback-memory stats
```

Expected:

```text
All pytest tests pass.
compileall exits with code 0.
feedback-memory --help prints usage.
feedback-memory context prints [Feedback Memory Context].
feedback-memory stats prints total_vector_count and namespace rows.
```

- [ ] **Step 3: Check secret safety**

Run:

```bash
git ls-files | rg '^\.env$|^\.env\.' || true
rg -n "sk-[A-Za-z0-9]{20,}|pcsk_[A-Za-z0-9_]{20,}|PINECONE_API_KEY=.*[A-Za-z0-9_]{20,}|OPENAI_API_KEY=.*[A-Za-z0-9_]{20,}" --glob '!data/processed/**' --glob '!.env' .
```

Expected:

```text
No real API keys are printed.
.env.example may contain placeholder values only.
```

- [ ] **Step 4: Commit docs**

```bash
git add README.md
git commit -m "docs: add feedback memory cli usage"
```

---

## Self-Review

- Spec coverage:
  - Standalone CLI: Tasks 5-7.
  - Plugin-ready structure: Task 4 exposes pure adapter functions.
  - No `gpt-4.1-mini` answer generation: Tasks 1-5 use only retrieval, context formatting, subprocess agent invocation, and feedback storage.
  - Automatic post-run score prompt: Task 5 `run` command asks for 1-5 or skip.
  - RAG/Pinecone storage after score: Task 3 and Task 5 call `remember_feedback()`.
  - Debug/admin commands: Task 6 provides `stats` and `fetch`.
- Placeholder scan: no task contains unresolved placeholder markers or unspecified implementation.
- Type consistency:
  - `retrieve_memory_context()` returns `str`.
  - `remember_feedback()` returns `CodingLog`.
  - `AgentRunResult` fields are `exit_code`, `stdout`, `stderr`.
  - CLI tests import the same names defined in the planned modules.
