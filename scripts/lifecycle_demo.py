import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # PYTHONPATH 없이 repo root에서 실행해도 로컬 패키지를 import할 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.config import load_settings
from feedback_rag.embeddings import embed_texts
from feedback_rag.lifecycle import (
    compare_fetch_query,
    maybe_run_delete_examples,
    run_update_example,
    summarize_fetch_query,
)
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index


DEMO_TEXT = "수명주기 데모용 로그"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Pinecone lifecycle demo.")
    parser.add_argument(
        "--apply-deletes",
        action="store_true",
        help="Execute ID/filter/delete_all examples in the demo_lifecycle namespace.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings()

    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    # 한 문장만 임베딩해서 lifecycle 전용 레코드의 upsert/update/query 시연에 재사용합니다.
    embedding = embed_texts(openai_client, [DEMO_TEXT])[0]

    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    index = get_index(pinecone_client, settings)

    run_update_example(index, embedding)
    comparison = compare_fetch_query(index, embedding)
    deletes_ran = maybe_run_delete_examples(index, apply_deletes=args.apply_deletes)
    summary = summarize_fetch_query(comparison)

    print(f"Fetch seconds: {comparison['fetch_seconds']:.6f}")
    print(f"Query seconds: {comparison['query_seconds']:.6f}")
    for key, value in summary.items():
        print(f"{key}={value}")
    if not deletes_ran:
        print(
            "Dry run: delete examples were not applied. "
            "Re-run with --apply-deletes to execute them in demo_lifecycle."
        )
    print("Lifecycle demo completed in demo_lifecycle namespace")


if __name__ == "__main__":
    main()
