import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # repo root에서 PYTHONPATH 없이 실행해도 src 패키지를 찾을 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.experiments import build_topk_row, write_rows_csv
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index
from feedback_rag.rag.generate import question_answering
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import retrieve


PROMPT = "간단한 할 일 관리 웹앱을 만들어줘"
NAMESPACE = "frontend"
TOPK_VALUES = [1, 3, 5, 10]
MIN_SCORE = 4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run or plan the top_k RAG experiment.")
    parser.add_argument("--run", action="store_true", help="Execute live OpenAI/Pinecone calls.")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--namespace", default=NAMESPACE)
    parser.add_argument("--top-k", nargs="+", type=int, default=TOPK_VALUES)
    parser.add_argument("--min-score", type=int, default=MIN_SCORE)
    return parser.parse_args(argv)


def print_plan(prompt: str, namespace: str, topk_values: list[int], min_score: int) -> None:
    print("Dry run only. Pass --run to execute live OpenAI/Pinecone calls.")
    print(f"prompt={prompt}")
    print(f"namespace={namespace}")
    print(f"top_k={topk_values}")
    print(f"min_score={min_score}")


def run_topk_experiment(
    prompt: str,
    namespace: str,
    topk_values: list[int],
    min_score: int,
    output_dir: Path,
    openai_client,
    pinecone_index,
    chat_model: str,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for top_k in topk_values:
        try:
            # 각 top_k마다 같은 질문과 네임스페이스를 유지해 검색 개수 차이만 비교합니다.
            docs, sources = retrieve(
                prompt,
                top_k,
                namespace,
                openai_client=openai_client,
                pinecone_index=pinecone_index,
                min_score=min_score,
            )
            rag_prompt = prompt_with_context_builder(prompt, docs)
            answer = question_answering(rag_prompt, sources, chat_model=chat_model, openai_client=openai_client)
        except Exception as exc:
            error = f"top_k={top_k} namespace={namespace}: {exc}"
            rows.append(build_topk_row(prompt, namespace, top_k, "", [], status="error", error=error))
            continue

        (output_dir / f"topk_{top_k}.md").write_text(answer, encoding="utf-8")
        rows.append(build_topk_row(prompt, namespace, top_k, answer, sources))

    return rows


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.run:
        print_plan(args.prompt, args.namespace, args.top_k, args.min_score)
        return

    settings = load_settings()

    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    pinecone_index = get_index(pinecone_client, settings)

    output_dir = REPO_ROOT / "outputs" / "topk"
    summary_path = output_dir / "topk_summary.csv"
    rows = run_topk_experiment(
        prompt=args.prompt,
        namespace=args.namespace,
        topk_values=args.top_k,
        min_score=args.min_score,
        output_dir=output_dir,
        openai_client=openai_client,
        pinecone_index=pinecone_index,
        chat_model=CHAT_MODEL,
    )
    write_rows_csv(rows, summary_path)
    print("Wrote outputs/topk/topk_summary.csv")


if __name__ == "__main__":
    main()
