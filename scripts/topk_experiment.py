from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # repo root에서 PYTHONPATH 없이 실행해도 src 패키지를 찾을 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.config import load_settings
from feedback_rag.constants import CHAT_MODEL
from feedback_rag.experiments import build_topk_rows, write_rows_csv
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index, get_index
from feedback_rag.rag.generate import question_answering
from feedback_rag.rag.prompt import prompt_with_context_builder
from feedback_rag.rag.retrieve import retrieve


PROMPT = "간단한 할 일 관리 웹앱을 만들어줘"
NAMESPACE = "frontend"
TOPK_VALUES = [1, 3, 5, 10]


def main() -> None:
    settings = load_settings()

    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    pinecone_index = get_index(pinecone_client, settings)

    output_dir = REPO_ROOT / "outputs" / "topk"
    output_dir.mkdir(parents=True, exist_ok=True)

    answer_lengths: dict[int, int] = {}
    for top_k in TOPK_VALUES:
        # 각 top_k마다 같은 질문과 네임스페이스를 유지해 검색 개수 차이만 비교합니다.
        docs, sources = retrieve(
            PROMPT,
            top_k,
            NAMESPACE,
            openai_client=openai_client,
            pinecone_index=pinecone_index,
            min_score=4,
        )
        rag_prompt = prompt_with_context_builder(PROMPT, docs)
        answer = question_answering(rag_prompt, sources, chat_model=CHAT_MODEL, openai_client=openai_client)

        (output_dir / f"topk_{top_k}.md").write_text(answer, encoding="utf-8")
        answer_lengths[top_k] = len(answer)

    summary_path = output_dir / "topk_summary.csv"
    rows = build_topk_rows(PROMPT, NAMESPACE, TOPK_VALUES, answer_lengths)
    write_rows_csv(rows, summary_path)
    print("Wrote outputs/topk/topk_summary.csv")


if __name__ == "__main__":
    main()
