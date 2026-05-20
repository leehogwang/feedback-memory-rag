from pathlib import Path
import tomllib

import feedback_rag.cli as cli

from feedback_rag.agent_adapter import AgentRunResult


def test_context_command_prints_memory_context(monkeypatch, capsys):
    calls = []

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls.append(
            {
                "user_prompt": user_prompt,
                "namespace": namespace,
                "top_k": top_k,
                "min_score": min_score,
                "framework": framework,
            }
        )
        return "[Feedback Memory Context]\n검색 결과"

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)

    exit_code = cli.main(
        [
            "context",
            "작업 요청",
            "--namespace",
            "frontend",
            "--top-k",
            "3",
            "--min-score",
            "5",
            "--framework",
            "react",
        ]
    )

    assert exit_code == 0
    assert calls == [
        {
            "user_prompt": "작업 요청",
            "namespace": "frontend",
            "top_k": 3,
            "min_score": 5,
            "framework": "react",
        }
    ]
    assert capsys.readouterr().out == "[Feedback Memory Context]\n검색 결과\n"


def test_search_command_is_alias_for_context(monkeypatch, capsys):
    calls = []

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls.append((user_prompt, namespace, top_k, min_score, framework))
        return "alias context"

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)

    exit_code = cli.main(["search", "작업 요청", "--namespace", "debugging"])

    assert exit_code == 0
    assert calls == [("작업 요청", "debugging", 5, 4, "")]
    assert capsys.readouterr().out == "alias context\n"


def test_context_command_joins_unquoted_prompt_and_auto_selects_namespace(monkeypatch, capsys):
    calls = []

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls.append((user_prompt, namespace, top_k, min_score, framework))
        return "auto namespace context"

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.main(["context", "카페", "광고", "페이지", "만들어줘"])

    assert exit_code == 0
    assert calls == [("카페 광고 페이지 만들어줘", "frontend", 5, 4, "")]
    assert capsys.readouterr().out == "auto namespace context\n"


def test_colon_context_entrypoint_uses_context_command(monkeypatch, capsys):
    calls = []

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls.append((user_prompt, namespace, top_k, min_score, framework))
        return "colon context"

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.context_main(["카페", "광고", "페이지", "만들어줘"])

    assert exit_code == 0
    assert calls == [("카페 광고 페이지 만들어줘", "frontend", 5, 4, "")]
    assert capsys.readouterr().out == "colon context\n"


def test_colon_search_entrypoint_uses_search_command(monkeypatch, capsys):
    calls = []

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls.append((user_prompt, namespace, top_k, min_score, framework))
        return "colon search"

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.search_main(["카페", "광고", "--namespace", "frontend"])

    assert exit_code == 0
    assert calls == [("카페 광고", "frontend", 5, 4, "")]
    assert capsys.readouterr().out == "colon search\n"


def test_stats_command_prints_summary(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: type("Settings", (), {"pinecone_index_name": "feedback-rag"})())
    monkeypatch.setattr(cli, "create_pinecone_client", lambda settings: object())
    monkeypatch.setattr(
        cli,
        "get_index",
        lambda client, settings: type("Index", (), {"describe_index_stats": lambda self: "stats"})(),
    )
    monkeypatch.setattr(
        cli,
        "describe_index_summary",
        lambda stats: ({"total_vector_count": 300}, [{"namespace": "frontend", "pinecone_vectors": 60}]),
    )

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


def test_fetch_command_derives_namespace_from_log_id(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "load_settings", lambda: type("Settings", (), {"pinecone_index_name": "feedback-rag"})())
    monkeypatch.setattr(cli, "create_pinecone_client", lambda settings: object())
    monkeypatch.setattr(cli, "get_index", lambda client, settings: object())

    def fake_fetch_log_metadata(index, namespace, log_id):
        calls.append((namespace, log_id))
        return {
            "title": "frontend feedback log #001",
            "url": "log://frontend/frontend-0001",
            "user_score": 5,
            "text": "사용자 요청:\n카페 광고",
        }

    monkeypatch.setattr(cli, "fetch_log_metadata", fake_fetch_log_metadata)

    exit_code = cli.fetch_main(["frontend-0001"])

    assert exit_code == 0
    assert calls == [("frontend", "frontend-0001")]
    assert "frontend feedback log #001" in capsys.readouterr().out


def test_colon_stats_entrypoint(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", lambda: type("Settings", (), {"pinecone_index_name": "feedback-rag"})())
    monkeypatch.setattr(cli, "create_pinecone_client", lambda settings: object())
    monkeypatch.setattr(
        cli,
        "get_index",
        lambda client, settings: type("Index", (), {"describe_index_stats": lambda self: "stats"})(),
    )
    monkeypatch.setattr(
        cli,
        "describe_index_summary",
        lambda stats: ({"total_vector_count": 300}, [{"namespace": "frontend", "pinecone_vectors": 60}]),
    )

    exit_code = cli.stats_main([])

    assert exit_code == 0
    assert "total_vector_count: 300" in capsys.readouterr().out


def test_colon_fetch_entrypoint(monkeypatch, capsys):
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
            "text": "사용자 요청:\n카페 광고",
        },
    )

    exit_code = cli.fetch_main(["frontend-0001", "--namespace", "frontend"])

    assert exit_code == 0
    assert "frontend feedback log #001" in capsys.readouterr().out


def test_remember_command_saves_feedback_without_running_agent(monkeypatch, capsys):
    calls = []

    def fake_remember_feedback(**kwargs):
        calls.append(kwargs)
        return type("Log", (), {"id": "frontend-2026-05-17-abcd1234", "namespace": "frontend"})()

    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)

    exit_code = cli.main(
        [
            "remember",
            "--prompt",
            "간단한 할 일 관리 웹앱 만들어줘",
            "--summary",
            "localStorage 기반 todo CRUD를 구현했다.",
            "--score",
            "5",
            "--namespace",
            "frontend",
            "--framework",
            "react",
            "--style",
            "compact",
            "--task-kind",
            "web-app",
        ]
    )

    assert exit_code == 0
    assert calls == [
        {
            "user_prompt": "간단한 할 일 관리 웹앱 만들어줘",
            "result_summary": "localStorage 기반 todo CRUD를 구현했다.",
            "user_score": 5,
            "namespace": "frontend",
            "framework": "react",
            "style": "compact",
            "task_kind": "web-app",
        }
    ]
    assert "saved: frontend/frontend-2026-05-17-abcd1234" in capsys.readouterr().out


def test_remember_command_rejects_invalid_score(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: calls.append(kwargs))

    exit_code = cli.main(
        [
            "remember",
            "--prompt",
            "작업 요청",
            "--summary",
            "작업 요약",
            "--score",
            "6",
            "--namespace",
            "frontend",
        ]
    )

    assert exit_code == 2
    assert calls == []
    assert "score must be 1-5 or skip" in capsys.readouterr().err


def test_colon_remember_entrypoint(monkeypatch, capsys):
    calls = []

    def fake_remember_feedback(**kwargs):
        calls.append(kwargs)
        return type("Log", (), {"id": "frontend-2026-05-17-abcd1234", "namespace": "frontend"})()

    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)

    exit_code = cli.remember_main(
        [
            "--prompt",
            "카페 광고 페이지 만들어줘",
            "--summary",
            "고급 카페 광고 페이지를 구현했다.",
            "--score",
            "5",
            "--namespace",
            "frontend",
        ]
    )

    assert exit_code == 0
    assert calls[0]["user_prompt"] == "카페 광고 페이지 만들어줘"
    assert calls[0]["namespace"] == "frontend"
    assert "saved: frontend/frontend-2026-05-17-abcd1234" in capsys.readouterr().out


def test_colon_remember_entrypoint_joins_unquoted_fields_and_auto_selects_namespace(monkeypatch, capsys):
    calls = []

    def fake_remember_feedback(**kwargs):
        calls.append(kwargs)
        return type("Log", (), {"id": "frontend-2026-05-17-abcd1234", "namespace": "frontend"})()

    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.remember_main(
        [
            "--prompt",
            "카페",
            "광고",
            "페이지",
            "만들어줘",
            "--summary",
            "고급",
            "카페",
            "광고",
            "페이지를",
            "구현했다.",
            "--score",
            "5",
        ]
    )

    assert exit_code == 0
    assert calls[0]["user_prompt"] == "카페 광고 페이지 만들어줘"
    assert calls[0]["result_summary"] == "고급 카페 광고 페이지를 구현했다."
    assert calls[0]["namespace"] == "frontend"
    assert "saved: frontend/frontend-2026-05-17-abcd1234" in capsys.readouterr().out


def test_remember_command_generates_summary_from_result_text(monkeypatch, capsys):
    calls = []

    def fake_remember_feedback(**kwargs):
        calls.append(kwargs)
        return type("Log", (), {"id": "frontend-2026-05-18-abcd1234", "namespace": "frontend"})()

    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")
    monkeypatch.setattr(
        cli,
        "_generated_summary",
        lambda prompt, result_text: f"LLM 요약: {prompt} / {result_text}",
    )

    exit_code = cli.remember_main(
        [
            "--prompt",
            "카페",
            "광고",
            "페이지",
            "만들어줘",
            "--result-text",
            "어두운",
            "커피",
            "hero를",
            "구현했다.",
            "--score",
            "5",
        ]
    )

    assert exit_code == 0
    assert calls[0]["user_prompt"] == "카페 광고 페이지 만들어줘"
    assert calls[0]["result_summary"] == "LLM 요약: 카페 광고 페이지 만들어줘 / 어두운 커피 hero를 구현했다."
    assert calls[0]["namespace"] == "frontend"
    assert "saved: frontend/frontend-2026-05-18-abcd1234" in capsys.readouterr().out


def test_remember_command_requires_result_when_summary_is_omitted(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.remember_main(["--prompt", "카페", "광고", "--score", "5"])

    assert exit_code == 2
    assert calls == []
    assert "summary generation requires --result-text or --result-file" in capsys.readouterr().err


def test_remember_command_reports_summary_generation_error(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")
    monkeypatch.setattr(cli, "_generated_summary", lambda prompt, result_text: (_ for _ in ()).throw(RuntimeError("Missing required environment variables: OPENAI_API_KEY")))

    exit_code = cli.remember_main(
        [
            "--prompt",
            "카페",
            "광고",
            "--result-text",
            "작업",
            "결과",
            "--score",
            "5",
        ]
    )

    assert exit_code == 2
    assert calls == []
    assert "Missing required environment variables: OPENAI_API_KEY" in capsys.readouterr().err


def test_default_command_invokes_agent_override_and_saves_score(monkeypatch, capsys):
    calls = {"retrieve": [], "build": [], "run": [], "remember": []}

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls["retrieve"].append((user_prompt, namespace, top_k, min_score, framework))
        return "memory context"

    def fake_build_agent_prompt(memory_context, user_prompt):
        calls["build"].append((memory_context, user_prompt))
        return "agent prompt"

    def fake_run_agent_command(command, prompt):
        calls["run"].append((command, prompt))
        return AgentRunResult(exit_code=0, stdout="작업 완료", stderr="주의 로그")

    def fake_remember_feedback(**kwargs):
        calls["remember"].append(kwargs)
        return object()

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)
    monkeypatch.setattr(cli, "build_agent_prompt", fake_build_agent_prompt)
    monkeypatch.setattr(cli, "run_agent_command", fake_run_agent_command)
    monkeypatch.setattr(cli, "remember_feedback", fake_remember_feedback)
    monkeypatch.setattr(cli, "input", lambda _prompt: "5")
    monkeypatch.setattr(cli, "_generated_summary", lambda prompt, result_text: "LLM이 작업 완료를 요약했다.")

    exit_code = cli.main(
        [
            "작업 요청",
            "--namespace",
            "frontend",
            "--agent-cmd",
            "codex",
            "exec",
        ]
    )

    assert exit_code == 0
    assert calls["retrieve"] == [("작업 요청", "frontend", 5, 4, "")]
    assert calls["build"] == [("memory context", "작업 요청")]
    assert calls["run"] == [(["codex", "exec"], "agent prompt")]
    assert calls["remember"] == [
        {
            "user_prompt": "작업 요청",
            "result_summary": "LLM이 작업 완료를 요약했다.",
            "user_score": 5,
            "namespace": "frontend",
            "framework": "general",
        }
    ]
    output = capsys.readouterr()
    assert "작업 완료" in output.out
    assert "주의 로그" in output.err


def test_default_command_runs_codex_agent_and_saves_score(monkeypatch, capsys):
    calls = {"retrieve": [], "build": [], "run": [], "remember": []}

    def fake_retrieve_memory_context(user_prompt, namespace, top_k=5, min_score=4, framework=""):
        calls["retrieve"].append((user_prompt, namespace, top_k, min_score, framework))
        return "memory context"

    def fake_build_agent_prompt(memory_context, user_prompt):
        calls["build"].append((memory_context, user_prompt))
        return "agent prompt"

    def fake_run_agent_command(command, prompt):
        calls["run"].append((command, prompt))
        return AgentRunResult(exit_code=0, stdout="작업 완료", stderr="")

    monkeypatch.setattr(cli, "retrieve_memory_context", fake_retrieve_memory_context)
    monkeypatch.setattr(cli, "build_agent_prompt", fake_build_agent_prompt)
    monkeypatch.setattr(cli, "run_agent_command", fake_run_agent_command)
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: calls["remember"].append(kwargs))
    monkeypatch.setattr(cli, "input", lambda _prompt: "5")
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")
    monkeypatch.setattr(cli, "_generated_summary", lambda prompt, result_text: "LLM이 기본 실행 결과를 요약했다.")

    exit_code = cli.main(["카페", "광고", "페이지", "만들어줘"])

    assert exit_code == 0
    assert calls["retrieve"] == [("카페 광고 페이지 만들어줘", "frontend", 5, 4, "")]
    assert calls["build"] == [("memory context", "카페 광고 페이지 만들어줘")]
    assert calls["run"] == [(["codex"], "agent prompt")]
    assert calls["remember"] == [
        {
            "user_prompt": "카페 광고 페이지 만들어줘",
            "result_summary": "LLM이 기본 실행 결과를 요약했다.",
            "user_score": 5,
            "namespace": "frontend",
            "framework": "general",
        }
    ]
    assert "작업 완료" in capsys.readouterr().out


def test_default_command_keeps_agent_cmd_override(monkeypatch):
    calls = {"run": []}

    monkeypatch.setattr(cli, "retrieve_memory_context", lambda *args, **kwargs: "memory context")
    monkeypatch.setattr(cli, "build_agent_prompt", lambda memory_context, user_prompt: "agent prompt")
    monkeypatch.setattr(
        cli,
        "run_agent_command",
        lambda command, prompt: calls["run"].append((command, prompt)) or AgentRunResult(exit_code=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: None)
    monkeypatch.setattr(cli, "input", lambda _prompt: "skip")
    monkeypatch.setattr(cli, "choose_namespace", lambda prompt: "frontend")

    exit_code = cli.main(["카페", "광고", "--agent-cmd", "claude"])

    assert exit_code == 0
    assert calls["run"] == [(["claude"], "agent prompt")]


def test_default_command_does_not_save_when_user_skips(monkeypatch, capsys):
    remember_calls = []

    monkeypatch.setattr(cli, "retrieve_memory_context", lambda *args, **kwargs: "memory context")
    monkeypatch.setattr(cli, "build_agent_prompt", lambda memory_context, user_prompt: "agent prompt")
    monkeypatch.setattr(
        cli,
        "run_agent_command",
        lambda command, prompt: AgentRunResult(exit_code=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: remember_calls.append(kwargs))
    monkeypatch.setattr(cli, "input", lambda _prompt: "skip")

    exit_code = cli.main(
        [
            "작업 요청",
            "--namespace",
            "frontend",
        ]
    )

    assert exit_code == 0
    assert remember_calls == []
    assert "저장을 건너뜁니다." in capsys.readouterr().out


def test_default_command_returns_2_for_invalid_user_score(monkeypatch, capsys):
    remember_calls = []

    monkeypatch.setattr(cli, "retrieve_memory_context", lambda *args, **kwargs: "memory context")
    monkeypatch.setattr(cli, "build_agent_prompt", lambda memory_context, user_prompt: "agent prompt")
    monkeypatch.setattr(
        cli,
        "run_agent_command",
        lambda command, prompt: AgentRunResult(exit_code=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(cli, "remember_feedback", lambda **kwargs: remember_calls.append(kwargs))
    monkeypatch.setattr(cli, "input", lambda _prompt: "6")

    exit_code = cli.main(
        [
            "작업 요청",
            "--namespace",
            "frontend",
        ]
    )

    assert exit_code == 2
    assert remember_calls == []
    assert "score must be 1-5 or skip" in capsys.readouterr().err


def test_pyproject_registers_colon_console_scripts():
    pyproject = tomllib.loads(Path("pyproject.toml").read_text())

    scripts = pyproject["project"]["scripts"]

    assert scripts["feedback-memory"] == "feedback_rag.cli:main"
    assert scripts["feedback-memory:context"] == "feedback_rag.cli:context_main"
    assert scripts["feedback-memory:search"] == "feedback_rag.cli:search_main"
    assert scripts["feedback-memory:stats"] == "feedback_rag.cli:stats_main"
    assert scripts["feedback-memory:fetch"] == "feedback_rag.cli:fetch_main"
    assert scripts["feedback-memory:remember"] == "feedback_rag.cli:remember_main"
    assert "feedback-memory:run" not in scripts
