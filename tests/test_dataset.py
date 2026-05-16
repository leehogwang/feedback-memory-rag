from pathlib import Path

import pytest

from feedback_rag.data_generation import generate_logs
from feedback_rag.dataset import batch_items, load_logs_jsonl, validate_namespace_counts, write_logs_jsonl


def test_write_and_load_logs_jsonl_roundtrip(tmp_path: Path):
    path = tmp_path / "coding_logs.jsonl"
    logs = generate_logs(per_namespace=2)

    write_logs_jsonl(logs, path)
    loaded = load_logs_jsonl(path)

    assert loaded == logs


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
