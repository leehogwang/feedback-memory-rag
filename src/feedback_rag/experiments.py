from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TOPK_FIELDNAMES = ["prompt", "namespace", "top_k", "answer_length"]


def build_topk_rows(
    prompt: str,
    namespace: str,
    topk_values: Sequence[int],
    answer_lengths: Mapping[int, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for top_k in topk_values:
        # 누락된 top_k 결과는 KeyError로 바로 드러내 실험 요약이 조용히 틀어지지 않게 합니다.
        rows.append(
            {
                "prompt": prompt,
                "namespace": namespace,
                "top_k": top_k,
                "answer_length": answer_lengths[top_k],
            }
        )
    return rows


def write_rows_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=TOPK_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
