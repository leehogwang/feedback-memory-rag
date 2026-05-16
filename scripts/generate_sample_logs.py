from pathlib import Path

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import validate_namespace_counts, write_logs_jsonl


OUTPUT_PATH = Path("data/raw/coding_logs.jsonl")


def main() -> None:
    logs = generate_logs(per_namespace=60)
    validate_namespace_counts(logs, minimum_per_namespace=60)
    write_logs_jsonl(logs, OUTPUT_PATH)
    print(f"Wrote {len(logs)} logs to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
