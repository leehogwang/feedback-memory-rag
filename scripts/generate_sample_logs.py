from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    # PYTHONPATH 없이 repo root에서 실행해도 로컬 패키지를 import할 수 있게 합니다.
    sys.path.insert(0, str(SRC_DIR))

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import validate_namespace_counts, write_logs_jsonl


DISPLAY_PATH = Path("data/raw/coding_logs.jsonl")
OUTPUT_PATH = REPO_ROOT / DISPLAY_PATH


def main() -> None:
    logs = generate_logs(per_namespace=60)
    validate_namespace_counts(logs, minimum_per_namespace=60)
    write_logs_jsonl(logs, OUTPUT_PATH)
    print(f"Wrote {len(logs)} logs to {DISPLAY_PATH}")


if __name__ == "__main__":
    main()
