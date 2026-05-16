import csv

import pytest

from feedback_rag.experiments import build_topk_rows, write_rows_csv


def test_build_topk_rows_records_all_requested_values():
    rows = build_topk_rows(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        topk_values=[1, 3, 5, 10],
        answer_lengths={1: 100, 3: 180, 5: 210, 10: 260},
    )

    assert [row["top_k"] for row in rows] == [1, 3, 5, 10]
    assert rows[0]["namespace"] == "frontend"
    assert rows[3]["answer_length"] == 260


def test_build_topk_rows_requires_answer_length_for_each_topk():
    with pytest.raises(KeyError):
        build_topk_rows(
            prompt="간단한 할 일 관리 웹앱을 만들어줘",
            namespace="frontend",
            topk_values=[1, 3],
            answer_lengths={1: 100},
        )


def test_write_rows_csv_writes_header_and_rows(tmp_path):
    rows = [
        {
            "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
            "namespace": "frontend",
            "top_k": 1,
            "answer_length": 100,
        },
        {
            "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
            "namespace": "frontend",
            "top_k": 3,
            "answer_length": 180,
        },
    ]

    output_path = tmp_path / "nested" / "topk_summary.csv"
    write_rows_csv(rows, output_path)

    with output_path.open(newline="", encoding="utf-8") as csv_file:
        assert list(csv.DictReader(csv_file)) == [
            {
                "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
                "namespace": "frontend",
                "top_k": "1",
                "answer_length": "100",
            },
            {
                "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
                "namespace": "frontend",
                "top_k": "3",
                "answer_length": "180",
            },
        ]
