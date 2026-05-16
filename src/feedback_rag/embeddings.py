from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from feedback_rag.constants import BATCH_SIZE, EMBEDDING_DIMENSION, EMBEDDING_MODEL
from feedback_rag.dataset import batch_items
from feedback_rag.models import CodingLog


def embed_texts(client, texts: Sequence[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not texts:
        return []

    embeddings: list[list[float]] = []
    for batch in batch_items(list(texts), batch_size):
        # OpenAI 응답의 data 순서는 입력 텍스트 순서와 같으므로 배치별로 이어 붙입니다.
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        batch_embeddings = [item.embedding for item in response.data]
        if len(batch_embeddings) != len(batch):
            raise ValueError(
                f"embedding response length mismatch: requested {len(batch)}, got {len(batch_embeddings)}"
            )
        embeddings.extend(batch_embeddings)
    return embeddings


def embedding_cache_key(log: CodingLog, model: str = EMBEDDING_MODEL) -> str:
    text_hash = hashlib.sha256(log.embedding_text().encode("utf-8")).hexdigest()
    return f"{model}:{log.id}:{text_hash}"


def _validate_embedding(value: Any, expected_dimension: int) -> list[float]:
    if not isinstance(value, list):
        raise ValueError("Malformed embedding cache: embedding must be a list")
    if len(value) != expected_dimension:
        raise ValueError(
            f"Malformed embedding cache: expected dimension {expected_dimension}, got {len(value)}"
        )
    if not all(isinstance(item, (int, float)) for item in value):
        raise ValueError("Malformed embedding cache: embedding values must be numeric")
    return [float(item) for item in value]


def load_embedding_cache(path: Path | str, expected_dimension: int = EMBEDDING_DIMENSION) -> dict[str, list[float]]:
    cache_path = Path(path)
    if not cache_path.exists():
        return {}

    with cache_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError("Malformed embedding cache: root must be an object")

    cache: dict[str, list[float]] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key:
            raise ValueError("Malformed embedding cache: keys must be non-empty strings")
        cache[key] = _validate_embedding(value, expected_dimension)
    return cache


def save_embedding_cache(path: Path | str, cache: dict[str, list[float]]) -> None:
    cache_path = Path(path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None

    try:
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temp_path = Path(file.name)
            json.dump(cache, file, ensure_ascii=False, sort_keys=True)
            file.write("\n")
            file.flush()
        temp_path.replace(cache_path)
        temp_path = None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def embed_logs_with_cache(
    client,
    logs: Sequence[CodingLog],
    cache_path: Path | str,
    batch_size: int = BATCH_SIZE,
    expected_dimension: int = EMBEDDING_DIMENSION,
) -> list[list[float]]:
    cache = load_embedding_cache(cache_path, expected_dimension=expected_dimension)
    keys = [embedding_cache_key(log) for log in logs]
    missing_positions = [position for position, key in enumerate(keys) if key not in cache]

    if missing_positions:
        texts = [logs[position].embedding_text() for position in missing_positions]
        new_embeddings = embed_texts(client, texts, batch_size=batch_size)
        for position, embedding in zip(missing_positions, new_embeddings, strict=True):
            # 새로 받은 값도 차원을 검증한 뒤 저장해 다음 실행에서 비용을 쓰지 않게 합니다.
            cache[keys[position]] = _validate_embedding(embedding, expected_dimension)
        save_embedding_cache(cache_path, cache)

    return [cache[key] for key in keys]
