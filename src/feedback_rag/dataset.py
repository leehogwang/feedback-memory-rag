from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TypeVar

from feedback_rag.constants import BATCH_SIZE, NAMESPACES
from feedback_rag.models import CodingLog

T = TypeVar("T")


def write_logs_jsonl(logs: Iterable[CodingLog], path: Path | str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for log in logs:
            # 모델의 public 직렬화 메서드를 통과시켜 저장 스키마를 한 곳에서 관리합니다.
            payload = log.to_json_dict()
            file.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def load_logs_jsonl(path: Path | str) -> list[CodingLog]:
    logs: list[CodingLog] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {path}") from exc
            logs.append(CodingLog(**payload))
    return logs


def batch_items(items: Sequence[T], batch_size: int = BATCH_SIZE) -> Iterator[list[T]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    for start in range(0, len(items), batch_size):
        yield list(items[start:start + batch_size])


def validate_namespace_counts(logs: Iterable[CodingLog], minimum_per_namespace: int = 60) -> dict[str, int]:
    counts = Counter(log.namespace for log in logs)
    missing = {
        namespace: counts.get(namespace, 0)
        for namespace in NAMESPACES
        if counts.get(namespace, 0) < minimum_per_namespace
    }
    if missing:
        raise ValueError(f"Not enough logs per namespace: {missing}")
    return {namespace: counts.get(namespace, 0) for namespace in NAMESPACES}
