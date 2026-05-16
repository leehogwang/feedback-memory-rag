from collections import Counter

from feedback_rag.constants import NAMESPACES
from feedback_rag.data_generation import generate_logs


def test_generate_logs_creates_300_balanced_logs():
    logs = generate_logs(per_namespace=60)

    assert len(logs) == 300
    counts = Counter(log.namespace for log in logs)
    assert counts == {namespace: 60 for namespace in NAMESPACES}


def test_generated_frontend_logs_include_demo_prompt_and_high_score():
    logs = generate_logs(per_namespace=60)
    matches = [
        log for log in logs
        if log.namespace == "frontend" and "할 일 관리 웹앱" in log.prompt and log.user_score == 5
    ]

    assert matches
    assert "모바일" in matches[0].design_choices
    assert matches[0].url.startswith("log://frontend/")
