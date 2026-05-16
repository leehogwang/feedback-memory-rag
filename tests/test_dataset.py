from pathlib import Path
import subprocess
import sys

import pytest

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import batch_items, load_logs_jsonl, validate_namespace_counts, write_logs_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_write_and_load_logs_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "coding_logs.jsonl"
    logs = generate_logs(per_namespace=2)

    write_logs_jsonl(logs, path)
    loaded = load_logs_jsonl(path)

    assert loaded == logs


def test_write_logs_jsonl_preserves_target_when_atomic_replace_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "coding_logs.jsonl"
    path.write_text("existing\n", encoding="utf-8")

    def fail_replace(self: Path, target: Path) -> Path:
        raise RuntimeError("replace failed")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(RuntimeError, match="replace failed"):
        write_logs_jsonl(generate_logs(per_namespace=1), path)

    assert path.read_text(encoding="utf-8") == "existing\n"


def test_batch_items_uses_exact_batch_sizes():
    batches = list(batch_items(list(range(205)), batch_size=100))

    assert [len(batch) for batch in batches] == [100, 100, 5]


def test_validate_namespace_counts_requires_minimum_per_namespace():
    logs = generate_logs(per_namespace=60)

    counts = validate_namespace_counts(logs, minimum_per_namespace=60)

    assert counts["frontend"] == 60
    assert counts["ai_modeling"] == 60


def test_validate_namespace_counts_rejects_short_namespace_counts():
    logs = generate_logs(per_namespace=59)

    with pytest.raises(ValueError):
        validate_namespace_counts(logs, minimum_per_namespace=60)


def test_generate_sample_logs_writes_repo_dataset_from_other_cwd(tmp_path: Path):
    script_path = REPO_ROOT / "scripts" / "generate_sample_logs.py"
    wrong_cwd_dataset = tmp_path / "data" / "raw" / "coding_logs.jsonl"

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )

    assert result.stdout.strip() == "Wrote 300 logs to data/raw/coding_logs.jsonl"
    assert not wrong_cwd_dataset.exists()
    assert sum(1 for _ in (REPO_ROOT / "data" / "raw" / "coding_logs.jsonl").open(encoding="utf-8")) == 300
