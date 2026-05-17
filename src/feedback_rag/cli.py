from __future__ import annotations

import argparse
import sys
from builtins import input

from feedback_rag.agent_adapter import build_agent_prompt, parse_user_score, run_agent_command
from feedback_rag.config import load_settings
from feedback_rag.memory import remember_feedback, retrieve_memory_context
from feedback_rag.pinecone_store import create_pinecone_client, get_index
from feedback_rag.repository_view import describe_index_summary, fetch_log_metadata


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

    run_parser = subparsers.add_parser(
        "run",
        help="Run an external agent with retrieved feedback memory.",
    )
    _add_context_arguments(run_parser)
    run_parser.add_argument(
        "--agent-cmd",
        nargs="+",
        required=True,
        help="External agent command to run. The built prompt is passed through stdin.",
    )

    subparsers.add_parser(
        "stats",
        help="Print Pinecone index summary and namespace vector counts.",
    )

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Fetch one feedback log metadata record by Pinecone vector ID.",
    )
    fetch_parser.add_argument("log_id", help="Feedback log vector ID to fetch.")
    fetch_parser.add_argument("--namespace", required=True, help="Pinecone namespace to fetch from.")
    return parser


def _add_context_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("prompt", help="Current user request.")
    parser.add_argument("--namespace", required=True, help="Pinecone namespace to search/store.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of memories to retrieve.")
    parser.add_argument("--min-score", type=int, default=4, help="Minimum stored user score.")
    parser.add_argument("--framework", default="", help="Optional framework metadata filter.")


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
    metadata = fetch_log_metadata(index, args.namespace, args.log_id)
    # Fetch 데모에서는 출처 확인에 필요한 핵심 메타데이터를 먼저 보여준 뒤 원문 text를 그대로 출력합니다.
    print(f"title: {metadata.get('title', '')}")
    print(f"url: {metadata.get('url', '')}")
    print(f"user_score: {metadata.get('user_score', '')}")
    print()
    print(metadata.get("text", ""))
    return 0


def _handle_context(args: argparse.Namespace) -> int:
    # CLI는 검색된 기억 문자열만 출력하며, 답변 생성을 위한 chat completion은 호출하지 않습니다.
    context = retrieve_memory_context(
        user_prompt=args.prompt,
        namespace=args.namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    print(context)
    return 0


def _handle_run(args: argparse.Namespace) -> int:
    # 기존 memory/adapter 코어를 조합해 외부 에이전트 CLI 앞단에서만 동작합니다.
    memory_context = retrieve_memory_context(
        user_prompt=args.prompt,
        namespace=args.namespace,
        top_k=args.top_k,
        min_score=args.min_score,
        framework=args.framework,
    )
    agent_prompt = build_agent_prompt(memory_context, args.prompt)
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

    remember_feedback(
        user_prompt=args.prompt,
        result_summary=_result_summary(result.stdout),
        user_score=user_score,
        namespace=args.namespace,
        framework=args.framework or "general",
    )
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in {"context", "search"}:
        return _handle_context(args)
    if args.command == "run":
        return _handle_run(args)
    if args.command == "stats":
        return _print_stats()
    if args.command == "fetch":
        return _print_fetch(args)
    parser.error(f"unknown command: {args.command}")
    return 2
