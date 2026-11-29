"""Unit tests for embedding providers."""

import pytest

from agentsieve.retrieval.embeddings import DeterministicEmbeddingProvider


def test_deterministic_embedding_has_configured_dimensions() -> None:
    provider = DeterministicEmbeddingProvider(dimensions=4)

    embedding = provider.embed("FastAPI")

    assert len(embedding) == 4


def test_deterministic_embedding_is_repeatable() -> None:
    provider = DeterministicEmbeddingProvider(dimensions=4)

    first = provider.embed("FastAPI")
    second = provider.embed("FastAPI")

    assert first == second


def test_deterministic_embedding_is_normalized() -> None:
    provider = DeterministicEmbeddingProvider(dimensions=4)

    embedding = provider.embed("FastAPI")

    magnitude = sum(value * value for value in embedding) ** 0.5

    assert magnitude == pytest.approx(1.0)


def test_empty_text_returns_zero_vector() -> None:
    provider = DeterministicEmbeddingProvider(dimensions=4)

    embedding = provider.embed("")

    assert embedding == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.parametrize("dimensions", [0, -1])
def test_embedding_provider_rejects_invalid_dimensions(
    dimensions: int,
) -> None:
    with pytest.raises(ValueError):
        DeterministicEmbeddingProvider(dimensions=dimensions)
