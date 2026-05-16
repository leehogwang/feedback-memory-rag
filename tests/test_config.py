import pytest

import feedback_rag.config as config
from feedback_rag.config import load_settings
from feedback_rag.constants import EMBEDDING_DIMENSION, EMBEDDING_MODEL, INDEX_METRIC


def test_assignment_model_constants_are_fixed():
    assert EMBEDDING_MODEL == "text-embedding-3-small"
    assert EMBEDDING_DIMENSION == 1536
    assert INDEX_METRIC == "cosine"


def test_load_settings_fails_fast_when_required_keys_missing(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_INDEX_NAME", raising=False)

    with pytest.raises(RuntimeError) as exc:
        load_settings()

    message = str(exc.value)
    assert "OPENAI_API_KEY" in message
    assert "PINECONE_API_KEY" in message
    assert "PINECONE_INDEX_NAME" in message


def test_load_settings_reads_environment(monkeypatch):
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone")
    monkeypatch.setenv("PINECONE_INDEX_NAME", "feedback-coding-agent-rag")
    monkeypatch.setenv("PINECONE_CLOUD", "aws")
    monkeypatch.setenv("PINECONE_REGION", "us-east-1")

    settings = load_settings()

    assert settings.openai_api_key == "test-openai"
    assert settings.pinecone_api_key == "test-pinecone"
    assert settings.pinecone_index_name == "feedback-coding-agent-rag"
    assert settings.pinecone_cloud == "aws"
    assert settings.pinecone_region == "us-east-1"
