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
