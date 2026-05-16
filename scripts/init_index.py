from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # PYTHONPATH 없이 repo root에서 실행해도 로컬 패키지를 import할 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.config import load_settings
from feedback_rag.pinecone_store import create_pinecone_client, ensure_index


def main() -> None:
    settings = load_settings()
    client = create_pinecone_client(settings)
    ensure_index(client, settings)
    print(f"Initialized Pinecone index {settings.pinecone_index_name}")


if __name__ == "__main__":
    main()
