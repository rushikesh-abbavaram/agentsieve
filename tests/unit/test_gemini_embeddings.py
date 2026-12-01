from types import SimpleNamespace

from agentsieve.retrieval.embeddings import GeminiEmbeddingProvider


class FakeEmbeddingsClient:
    """Fake Gemini client for embedding tests."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

        self.models = SimpleNamespace(
            embed_content=self.embed_content,
        )

    def embed_content(
        self,
        *,
        model: str,
        contents: str,
        config: object,
    ) -> SimpleNamespace:
        self.calls.append(
            {
                "model": model,
                "contents": contents,
                "config": config,
            }
        )

        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(
                    values=[0.1, 0.2, 0.3],
                )
            ]
        )


def test_gemini_embedding_provider_returns_embedding() -> None:
    client = FakeEmbeddingsClient()

    provider = GeminiEmbeddingProvider(
        client=client,
        output_dimensionality=3,
    )

    embedding = provider.embed(
        "FastAPI dependency injection",
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert embedding == [0.1, 0.2, 0.3]


def test_gemini_embedding_provider_uses_configured_model() -> None:
    client = FakeEmbeddingsClient()

    provider = GeminiEmbeddingProvider(
        client=client,
        model="gemini-embedding-001",
    )

    provider.embed(
        "FastAPI dependency injection",
        task_type="RETRIEVAL_DOCUMENT",
    )

    assert client.calls[0]["model"] == "gemini-embedding-001"


def test_gemini_embedding_provider_requires_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    try:
        GeminiEmbeddingProvider(api_key=None, client=None)
    except ValueError as exc:
        assert "GEMINI_API_KEY" in str(exc)
    else:
        raise AssertionError("Expected ValueError when API key is missing.")


def test_gemini_embedding_provider_uses_retrieval_task_type() -> None:
    client = FakeEmbeddingsClient()

    provider = GeminiEmbeddingProvider(client=client)

    provider.embed(
        "FastAPI dependency injection",
        task_type="RETRIEVAL_QUERY",
    )

    config = client.calls[0]["config"]

    assert config.task_type == "RETRIEVAL_QUERY"


def test_gemini_embedding_provider_uses_document_task_type() -> None:
    client = FakeEmbeddingsClient()

    provider = GeminiEmbeddingProvider(client=client)

    provider.embed(
        "FastAPI dependency injection",
        task_type="RETRIEVAL_DOCUMENT",
    )

    config = client.calls[0]["config"]

    assert config.task_type == "RETRIEVAL_DOCUMENT"
