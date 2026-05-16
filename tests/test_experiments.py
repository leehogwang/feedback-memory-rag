import csv
import importlib.util
from pathlib import Path

import pytest

from feedback_rag.experiments import build_topk_row, build_topk_rows, write_rows_csv


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "topk_experiment.py"
SPEC = importlib.util.spec_from_file_location("topk_experiment", SCRIPT_PATH)
topk_experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(topk_experiment)


class FakeSource:
    def __init__(self, title, url, score):
        self.title = title
        self.url = url
        self.score = score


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
    assert rows[0]["status"] == "ok"
    assert rows[0]["source_count"] == 0


def test_build_topk_row_records_source_evidence():
    row = build_topk_row(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        top_k=3,
        answer="본문 답변",
        sources=[
            FakeSource("frontend task #001", "log://frontend/frontend-0001", 0.91),
            FakeSource("frontend task #002", "log://frontend/frontend-0002", 0.83),
        ],
    )

    assert row == {
        "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
        "namespace": "frontend",
        "top_k": 3,
        "answer_length": 5,
        "source_count": 2,
        "top_source_title": "frontend task #001",
        "top_source_url": "log://frontend/frontend-0001",
        "top_source_score": 0.91,
        "status": "ok",
        "error": "",
    }


def test_build_topk_row_rejects_nonpositive_topk():
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        build_topk_row(
            prompt="간단한 할 일 관리 웹앱을 만들어줘",
            namespace="frontend",
            top_k=0,
            answer="",
            sources=[],
        )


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
            "source_count": 1,
            "top_source_title": "frontend task #001",
            "top_source_url": "log://frontend/frontend-0001",
            "top_source_score": 0.95,
            "status": "ok",
            "error": "",
        },
        {
            "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
            "namespace": "frontend",
            "top_k": 3,
            "answer_length": 180,
            "source_count": 0,
            "top_source_title": "",
            "top_source_url": "",
            "top_source_score": "",
            "status": "error",
            "error": "top_k=3 namespace=frontend: 실패",
        },
    ]

    output_path = tmp_path / "nested" / "topk_summary.csv"
    write_rows_csv(rows, output_path)

    with output_path.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        assert reader.fieldnames == [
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
        csv_rows = list(reader)

    assert csv_rows == [
        {
            "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
            "namespace": "frontend",
            "top_k": "1",
            "answer_length": "100",
            "source_count": "1",
            "top_source_title": "frontend task #001",
            "top_source_url": "log://frontend/frontend-0001",
            "top_source_score": "0.95",
            "status": "ok",
            "error": "",
        },
        {
            "prompt": "간단한 할 일 관리 웹앱을 만들어줘",
            "namespace": "frontend",
            "top_k": "3",
            "answer_length": "180",
            "source_count": "0",
            "top_source_title": "",
            "top_source_url": "",
            "top_source_score": "",
            "status": "error",
            "error": "top_k=3 namespace=frontend: 실패",
        },
    ]


def test_parse_args_defaults_to_dry_run():
    args = topk_experiment.parse_args([])

    assert args.run is False
    assert args.prompt == "간단한 할 일 관리 웹앱을 만들어줘"
    assert args.namespace == "frontend"
    assert args.top_k == [1, 3, 5, 10]
    assert args.min_score == 4


def test_main_dry_run_prints_plan_without_live_clients(capsys, monkeypatch):
    def fail_if_called():
        raise AssertionError("live settings should not be loaded during dry-run")

    monkeypatch.setattr(topk_experiment, "load_settings", fail_if_called)

    topk_experiment.main([])

    output = capsys.readouterr().out
    assert "Dry run only." in output
    assert "prompt=간단한 할 일 관리 웹앱을 만들어줘" in output
    assert "namespace=frontend" in output
    assert "top_k=[1, 3, 5, 10]" in output
    assert "min_score=4" in output


def test_run_topk_experiment_records_error_rows_without_markdown(tmp_path, monkeypatch):
    calls = []

    def fake_retrieve(query, top_k, namespace, openai_client, pinecone_index, min_score):
        if top_k == 3:
            raise RuntimeError("pinecone timeout")
        return [], [FakeSource("frontend task #001", "log://frontend/frontend-0001", 0.91)]

    def fake_prompt_builder(query, docs):
        return "RAG 프롬프트"

    def fake_question_answering(prompt, sources, chat_model, openai_client):
        calls.append((prompt, sources, chat_model, openai_client))
        return "본문 답변"

    monkeypatch.setattr(topk_experiment, "retrieve", fake_retrieve)
    monkeypatch.setattr(topk_experiment, "prompt_with_context_builder", fake_prompt_builder)
    monkeypatch.setattr(topk_experiment, "question_answering", fake_question_answering)

    rows = topk_experiment.run_topk_experiment(
        prompt="간단한 할 일 관리 웹앱을 만들어줘",
        namespace="frontend",
        topk_values=[1, 3],
        min_score=4,
        output_dir=tmp_path,
        openai_client=object(),
        pinecone_index=object(),
        chat_model="test-chat",
    )

    assert rows[0]["status"] == "ok"
    assert rows[0]["source_count"] == 1
    assert rows[1]["status"] == "error"
    assert rows[1]["error"] == "top_k=3 namespace=frontend: pinecone timeout"
    assert (tmp_path / "topk_1.md").exists()
    assert not (tmp_path / "topk_3.md").exists()
    assert calls
