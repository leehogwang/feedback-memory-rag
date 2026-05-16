from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # PYTHONPATH 없이 repo root에서 실행해도 로컬 패키지를 import할 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.config import load_settings
from feedback_rag.dataset import load_logs_jsonl, validate_namespace_counts
from feedback_rag.embeddings import embed_logs_with_cache
from feedback_rag.pinecone_store import (
    create_pinecone_client,
    ensure_index,
    get_index,
    group_vectors_by_namespace,
    upsert_grouped_vectors,
)


DISPLAY_PATH = Path("data/raw/coding_logs.jsonl")
INPUT_PATH = REPO_ROOT / DISPLAY_PATH
CACHE_PATH = REPO_ROOT / "data/processed/embeddings_cache.json"


def main() -> None:
    settings = load_settings()
    logs = load_logs_jsonl(INPUT_PATH)
    validate_namespace_counts(logs, minimum_per_namespace=60)

    from openai import OpenAI

    openai_client = OpenAI(api_key=settings.openai_api_key)
    embeddings = embed_logs_with_cache(openai_client, logs, CACHE_PATH)

    pinecone_client = create_pinecone_client(settings)
    ensure_index(pinecone_client, settings)
    index = get_index(pinecone_client, settings)
    grouped_vectors = group_vectors_by_namespace(logs, embeddings)
    total = upsert_grouped_vectors(index, grouped_vectors)

    print(f"Upserted {total} vectors into {settings.pinecone_index_name}")


if __name__ == "__main__":
    main()
