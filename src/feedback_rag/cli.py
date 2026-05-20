from __future__ import annotations

import argparse
import sys
from builtins import input

from feedback_rag.agent_adapter import build_agent_prompt, parse_user_score, run_agent_command
from feedback_rag.config import load_settings
from feedback_rag.constants import NAMESPACES
from feedback_rag.memory import remember_feedback, retrieve_memory_context
from feedback_rag.namespace import choose_namespace
from feedback_rag.pinecone_store import create_pinecone_client, get_index
from feedback_rag.repository_view import describe_index_summary, fetch_log_metadata
from feedback_rag.summary import summarize_feedback_result

COMMAND_NAMES = {"context", "search", "stats", "fetch", "remember"}
HELP_FLAGS = {"-h", "--help"}
DEFAULT_AGENT_CMD = ["codex"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feedback-memory",
        description="Retrieve and store feedback memory for external coding agents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command_name in ("context", "search"):
        context_parser = subparsers.add_parser(
            command_name,
            help="Print feedback memory context for a prompt.",
        )
        _add_context_arguments(context_parser)

    subparsers.add_parser(
        "stats",
        help="Print Pinecone index summary and namespace vector counts.",
    )

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch one feedback log metadata record by Pinecone vector ID.",
    )
    fetch_parser.add_argument("log_id", help="Feedback log vector ID to fetch.")
    fetch_parser.add_argument(
        "--namespace",
        help="Pinecone namespace to fetch from. Auto-derived from IDs like frontend-0001 when omitted.",
    )

    remember_parser = subparsers.add_parser(
        "remember",
        help="Store one scored feedback memory without running an external agent.",
    )
    remember_parser.add_argument(
        "--prompt",
        nargs="+",
        required=True,
        help="Original user request to store. Multiple words are joined.",
    )
    remember_parser.add_argument(
        "--summary",
        nargs="+",
        help="Optional agent-provided summary. If omitted, the CLI generates one from result text.",
    )
    remember_parser.add_argument("--result-text", nargs="+", help="Agent result text to summarize when --summary is omitted.")
    remember_parser.add_argument("--result-file", help="Path to a file containing agent result text to summarize.")
    remember_parser.add_argument("--score", required=True, help="User score from 1 to 5.")
    remember_parser.add_argument("--namespace", help="Pinecone namespace to store into. Auto-selected when omitted.")
    remember_parser.add_argument("--framework", default="general", help="Optional framework metadata.")
    remember_parser.add_argument("--style", default="concise", help="Optional style metadata.")
    remember_parser.add_argument("--task-kind", default="general", help="Optional task kind metadata.")
    return parser


def build_default_run_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feedback-memory",
        description="Run Codex with retrieved feedback memory, then ask for a score and remember the result.",
    )
    _add_context_arguments(parser)
    parser.add_argument(
        "--agent-cmd",
        nargs="+",
        default=DEFAULT_AGENT_CMD,
        help="External agent command to run. Defaults to codex.",
    )
    return parser


def _add_context_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt", nargs="+", help="Current user request. Multiple words are joined.")
    parser.add_argument("--namespace", help="Pinecone namespace to search/store. Auto-selected when omitted.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of memories to retrieve.")
    parser.add_argument("--min-score", type=int, default=4, help="Minimum stored user score.")
    parser.add_argument("--framework", default="", help="Optional framework metadata filter.")


def _joined_prompt(prompt_parts: list[str] | str) -> str:
    # 따옴표 없이 들어온 여러 단어를 원래 사용자의 한 문장 요청으로 복원합니다.
    if isinstance(prompt_parts, str):
        return prompt_parts
    return " ".join(prompt_parts).strip()


def _normalize_argv(argv: list[str] | None) -> list[str] | None:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        return argv
    first_arg = argv[0]
    if first_arg in COMMAND_NAMES or first_arg in HELP_FLAGS:
        return argv
    return argv


def _is_default_run_argv(argv: list[str] | None) -> bool:
    if not argv:
        return False
    first_arg = argv[0]
    return first_arg not in COMMAND_NAMES and first_arg not in HELP_FLAGS


def _selected_namespace(prompt: str, namespace: str | None) -> str:
    # 명시 namespace가 있으면 그대로 쓰고, 없으면 프롬프트 기반 라우터에 맡깁니다.
    return namespace or choose_namespace(prompt)


def _namespace_from_log_id(log_id: str, namespace: str | None) -> str:
    # fetch는 프롬프트가 없으므로 frontend-0001 같은 ID 접두어에서 namespace를 추론합니다.
    if namespace:
        return namespace
    for candidate in NAMESPACES:
        if log_id.startswith(f"{candidate}-"):
            return candidate
    raise ValueError("namespace is required when log_id does not start with a known namespace prefix")


def _print_streams(stdout: str, stderr: str) -> None:
    if stdout:
        print(stdout, end="" if stdout.endswith("\n") else "\n")
    if stderr:
        print(stderr, end="" if stderr.endswith("\n") else "\n", file=sys.stderr)


def _result_summary(stdout: str) -> str:
    summary = stdout.strip()
    if not summary:
        return "에이전트 실행 결과 stdout이 비어 있어 저장 가능한 요약이 없습니다."
    return summary[:1200]


def _read_result_file(path: str) -> str:
    # 플러그인/hook이 긴 작업 결과를 파일로 넘길 수 있게 하되, 파일이 없으면 즉시 실패합니다.
    return open(path, encoding="utf-8").read()


def _generated_summary(user_prompt: str, result_text: str) -> str:
    settings = load_settings()
    openai_client = _create_openai_client(settings)
    return summarize_feedback_result(user_prompt, result_text, openai_client=openai_client)


def _summary_from_remember_args(args: argparse.Namespace, prompt: str) -> str:
    if args.summary:
        return _joined_prompt(args.summary)
    if args.result_text:
        return _generated_summary(prompt, _joined_prompt(args.result_text))
    if args.result_file:
        return _generated_summary(prompt, _read_result_file(args.result_file))
    raise ValueError("summary generation requires --result-text or --result-file when --summary is omitted")


def _index_from_settings():
    # 설정 로드와 Pinecone index 핸들 생성을 한곳에 모아 stats/fetch 명령이 같은 연결 경로를 씁니다.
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
    try:
        namespace = _namespace_from_log_id(args.log_id, args.namespace)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    metadata = fetch_log_metadata(index, namespace, args.log_id)
    # Fetch 데모에서는 출처 확인에 필요한 핵심 메타데이터를 먼저 보여준 뒤 원문 text를 그대로 출력합니다.
    print(f"title: {metadata.get('title', '')}")
    print(f"url: {metadata.get('url', '')}")
    print(f"user_score: {metadata.get('user_score', '')}")
    print()
    print(metadata.get("text", ""))
    return 0


def _handle_context(args: argparse.Namespace) -> int:
    # CLI는 검색된 기억 문자열만 출력하며, 답변 생성을 위한 chat completion은 호출하지 않습니다.
    prompt = _joined_prompt(args.prompt)
    namespace = _selected_namespace(prompt, args.namespace)
    context = retrieve_memory_context(
        user_prompt=prompt,
        namespace=namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    print(context)
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    # 기존 memory/adapter 코어를 조합해 외부 에이전트 CLI 앞단에서만 동작합니다.
    prompt = _joined_prompt(args.prompt)
    namespace = _selected_namespace(prompt, args.namespace)
    memory_context = retrieve_memory_context(
        user_prompt=prompt,
        namespace=namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    agent_prompt = build_agent_prompt(memory_context, prompt)
    result = run_agent_command(args.agent_cmd, agent_prompt)
    _print_streams(result.stdout, result.stderr)

    raw_score = input("작업 결과 점수(1-5, skip으로 저장 생략): ")
    try:
        user_score = parse_user_score(raw_score)
    except ValueError as exc:
        # 사용자가 잘못 입력한 점수는 traceback 대신 CLI 오류 메시지로 안내합니다.
        print(str(exc), file=sys.stderr)
        return 2
    if user_score is None:
        print("저장을 건너뜁니다.")
        return result.exit_code

    try:
        result_summary = _generated_summary(prompt, result.stdout)
    except ValueError:
        result_summary = _result_summary(result.stdout)

    remember_feedback(
        user_prompt=prompt,
        result_summary=result_summary,
        user_score=user_score,
        namespace=namespace,
        framework=args.framework or "general",
    )
    return result.exit_code


def _handle_remember(args: argparse.Namespace) -> int:
    prompt = _joined_prompt(args.prompt)
    namespace = _selected_namespace(prompt, args.namespace)
    try:
        summary = _summary_from_remember_args(args, prompt)
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        user_score = parse_user_score(args.score)
    except ValueError as exc:
        # 플러그인이나 hook에서 잘못된 점수를 넘겨도 traceback 없이 CLI 오류로 끝냅니다.
        print(str(exc), file=sys.stderr)
        return 2
    if user_score is None:
        print("score must be 1-5", file=sys.stderr)
        return 2

    log = remember_feedback(
        user_prompt=prompt,
        result_summary=summary,
        user_score=user_score,
        namespace=namespace,
        framework=args.framework,
        style=args.style,
        task_kind=args.task_kind,
    )
    print(f"saved: {log.namespace}/{log.id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = _normalize_argv(argv)
    if _is_default_run_argv(argv):
        args = build_default_run_parser().parse_args(argv)
        return _handle_run(args)

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"context", "search"}:
        return _handle_context(args)
    if args.command == "stats":
        return _print_stats()
    if args.command == "fetch":
        return _print_fetch(args)
    if args.command == "remember":
        return _handle_remember(args)
    parser.error(f"unknown command: {args.command}")
    return 2


def _command_main(command: str, argv: list[str] | None = None) -> int:
    # feedback-memory:context 같은 콘솔 엔트리포인트를 기존 서브커맨드 파서로 연결합니다.
    forwarded_args = sys.argv[1:] if argv is None else argv
    return main([command, *forwarded_args])


def context_main(argv: list[str] | None = None) -> int:
    return _command_main("context", argv)


def search_main(argv: list[str] | None = None) -> int:
    return _command_main("search", argv)


def stats_main(argv: list[str] | None = None) -> int:
    return _command_main("stats", argv)


def fetch_main(argv: list[str] | None = None) -> int:
    return _command_main("fetch", argv)


def remember_main(argv: list[str] | None = None) -> int:
    return _command_main("remember", argv)
