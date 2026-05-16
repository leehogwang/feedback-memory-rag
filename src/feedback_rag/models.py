from dataclasses import dataclass
from typing import Any

from feedback_rag.constants import NAMESPACES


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
        if self.namespace not in NAMESPACES:
            raise ValueError(f"Invalid namespace: {self.namespace}")
        if self.user_score < 1 or self.user_score > 5:
            raise ValueError(f"user_score must be between 1 and 5: {self.user_score}")
        required = {
            "id": self.id,
            "prompt": self.prompt,
            "result_summary": self.result_summary,
            "design_choices": self.design_choices,
            "feedback_reason": self.feedback_reason,
            "title": self.title,
            "url": self.url,
        }
        empty = [name for name, value in required.items() if not value.strip()]
        if empty:
            raise ValueError(f"Empty required fields: {', '.join(empty)}")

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
        if not self.text or not self.title or not self.url:
            raise ValueError("Retrieved document metadata must include text, title, and url")

    def source(self) -> Source:
        return Source(title=self.title, url=self.url, score=self.score)
