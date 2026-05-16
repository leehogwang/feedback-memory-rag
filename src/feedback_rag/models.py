import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from feedback_rag.constants import NAMESPACES


# 출처 추적에 쓰는 문자열 필드는 공백만 있어도 실제 citation으로 쓸 수 없습니다.
def _invalid_required_strings(fields: dict[str, Any]) -> list[str]:
    return [name for name, value in fields.items() if not isinstance(value, str) or not value.strip()]


def _parse_yyyymmdd(value: str, field_name: str) -> int:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field_name} must use YYYY-MM-DD format: {value}") from exc
    return int(parsed.strftime("%Y%m%d"))


@dataclass(frozen=True)
class CodingLog:
    id: str
    namespace: str
    prompt: str
    result_summary: str
    design_choices: str
    feedback_reason: str
    user_score: int
    framework: str
    style: str
    task_kind: str
    created_at: str
    title: str
    url: str

    def __post_init__(self) -> None:
        required = {
            "id": self.id,
            "namespace": self.namespace,
            "prompt": self.prompt,
            "result_summary": self.result_summary,
            "design_choices": self.design_choices,
            "feedback_reason": self.feedback_reason,
            "framework": self.framework,
            "style": self.style,
            "task_kind": self.task_kind,
            "created_at": self.created_at,
            "title": self.title,
            "url": self.url,
        }
        invalid = _invalid_required_strings(required)
        if invalid:
            raise ValueError(f"Required string fields must be non-empty strings: {', '.join(invalid)}")
        if self.namespace not in NAMESPACES:
            raise ValueError(f"Invalid namespace: {self.namespace}")
        if self.user_score < 1 or self.user_score > 5:
            raise ValueError(f"user_score must be between 1 and 5: {self.user_score}")
        # Pinecone의 범위 비교 필터는 숫자 필드에 적용해야 하므로 날짜 형식을 미리 검증합니다.
        _parse_yyyymmdd(self.created_at, "created_at")

    def embedding_text(self) -> str:
        return (
            f"사용자 요청:\n{self.prompt}\n\n"
            f"작업 결과 요약:\n{self.result_summary}\n\n"
            f"구현 선택:\n{self.design_choices}\n\n"
            f"사용자 평가:\n점수: {self.user_score}\n이유: {self.feedback_reason}"
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "text": self.embedding_text(),
            "title": self.title,
            "url": self.url,
            "task_type": self.namespace,
            "user_score": self.user_score,
            "framework": self.framework,
            "style": self.style,
            "task_kind": self.task_kind,
            "created_at": self.created_at,
            "created_at_yyyymmdd": _parse_yyyymmdd(self.created_at, "created_at"),
        }

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "namespace": self.namespace,
            "prompt": self.prompt,
            "result_summary": self.result_summary,
            "design_choices": self.design_choices,
            "feedback_reason": self.feedback_reason,
            "user_score": self.user_score,
            "framework": self.framework,
            "style": self.style,
            "task_kind": self.task_kind,
            "created_at": self.created_at,
            "title": self.title,
            "url": self.url,
        }


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    score: float

    def __post_init__(self) -> None:
        invalid = _invalid_required_strings({"title": self.title, "url": self.url})
        if invalid:
            raise ValueError(f"Source fields must be non-empty strings: {', '.join(invalid)}")
        try:
            score = float(self.score)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Source score must be finite: {self.score}") from exc
        if not math.isfinite(score):
            raise ValueError(f"Source score must be finite: {self.score}")

    def to_markdown(self) -> str:
        return f"- {self.title} ({self.url}, score={self.score:.4f})"


@dataclass(frozen=True)
class RetrievedDoc:
    id: str
    text: str
    title: str
    url: str
    score: float

    def __post_init__(self) -> None:
        invalid = _invalid_required_strings({"text": self.text, "title": self.title, "url": self.url})
        if invalid:
            raise ValueError("Retrieved document metadata must include text, title, and url")

    def source(self) -> Source:
        return Source(title=self.title, url=self.url, score=self.score)
