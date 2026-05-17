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


def test_run_command_invokes_agent_and_saves_score(monkeypatch, capsys):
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

    exit_code = cli.main(
        [
            "run",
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
            "result_summary": "작업 완료",
            "user_score": 5,
            "namespace": "frontend",
            "framework": "general",
        }
    ]
    output = capsys.readouterr()
    assert "작업 완료" in output.out
    assert "주의 로그" in output.err


def test_run_command_does_not_save_when_user_skips(monkeypatch, capsys):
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
            "run",
            "작업 요청",
            "--namespace",
            "frontend",
            "--agent-cmd",
            "codex",
        ]
    )

    assert exit_code == 0
    assert remember_calls == []
    assert "저장을 건너뜁니다." in capsys.readouterr().out


def test_run_command_returns_2_for_invalid_user_score(monkeypatch, capsys):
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
            "run",
            "작업 요청",
            "--namespace",
            "frontend",
            "--agent-cmd",
            "codex",
        ]
    )

    assert exit_code == 2
    assert remember_calls == []
    assert "score must be 1-5 or skip" in capsys.readouterr().err
