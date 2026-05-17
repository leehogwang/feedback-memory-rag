import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentRunResult:
    exit_code: int
    stdout: str
    stderr: str


def build_agent_prompt(memory_context: str, user_prompt: str) -> str:
    if not isinstance(user_prompt, str) or not user_prompt.strip():
        raise ValueError("user_prompt must be a non-empty string")

    # 과거 피드백 기억은 먼저 배치해 에이전트가 현재 요청을 해석하기 전에 참고하도록 합니다.
    return (
        f"{memory_context}\n\n"
        "위 컨텍스트는 과거 사용자가 점수로 평가한 작업 기억입니다. "
        "현재 작업 방향을 정할 때 참고하되, 문장을 그대로 복사하지 마세요.\n\n"
        "사용자 요청:\n"
        f"{user_prompt.strip()}"
    )


def parse_user_score(raw_score: str) -> int | None:
    normalized = raw_score.strip().lower()
    if normalized in {"", "skip", "s"}:
        return None
    try:
        score = int(normalized)
    except ValueError as exc:
        raise ValueError("score must be 1-5 or skip") from exc
    if score < 1 or score > 5:
        raise ValueError("score must be 1-5 or skip")
    return score


def run_agent_command(command: list[str], prompt: str) -> AgentRunResult:
    if not command:
        raise ValueError("command is required")

    # 프롬프트는 stdin으로 전달해 CLI 명령의 인자 파싱과 사용자 요청 본문을 분리합니다.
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
