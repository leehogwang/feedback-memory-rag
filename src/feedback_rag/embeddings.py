from __future__ import annotations

from collections.abc import Sequence

from feedback_rag.constants import EMBEDDING_MODEL


def embed_texts(client, texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []

    # OpenAI 응답의 data 순서는 입력 텍스트 순서와 같으므로 그대로 리스트로 변환합니다.
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=list(texts))
    return [item.embedding for item in response.data]
