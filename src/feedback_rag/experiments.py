from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

TOPK_FIELDNAMES = [
    "prompt",
    "namespace",
    "top_k",
    "answer_length",
    "source_count",
    "top_source_title",
    "top_source_url",
    "top_source_score",
    "status",
    "error",
]


def validate_top_k(top_k: int) -> None:
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0: {top_k}")


def build_topk_row(
    prompt: str,
    namespace: str,
    top_k: int,
    answer: str,
    sources: Sequence[Any],
    status: str = "ok",
    error: str = "",
) -> dict[str, Any]:
    validate_top_k(top_k)
    top_source = sources[0] if sources else None

    # 보고서/영상에서 검색 근거를 바로 확인할 수 있도록 첫 번째 출처 정보를 CSV에 함께 남깁니다.
    return {
        "prompt": prompt,
        "namespace": namespace,
        "top_k": top_k,
        "answer_length": len(answer),
        "source_count": len(sources),
        "top_source_title": getattr(top_source, "title", "") if top_source else "",
        "top_source_url": getattr(top_source, "url", "") if top_source else "",
        "top_source_score": getattr(top_source, "score", "") if top_source else "",
        "status": status,
        "error": error,
    }


def build_topk_rows(
    prompt: str,
    namespace: str,
    topk_values: Sequence[int],
    answer_lengths: Mapping[int, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for top_k in topk_values:
        validate_top_k(top_k)
        # 누락된 top_k 결과는 KeyError로 바로 드러내 실험 요약이 조용히 틀어지지 않게 합니다.
        rows.append(
            {
                "prompt": prompt,
                "namespace": namespace,
                "top_k": top_k,
                "answer_length": answer_lengths[top_k],
                "source_count": 0,
                "top_source_title": "",
                "top_source_url": "",
                "top_source_score": "",
                "status": "ok",
                "error": "",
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
