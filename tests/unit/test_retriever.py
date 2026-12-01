from collections.abc import Sequence

import pytest

from agentsieve.ingestion.documents import Document
from agentsieve.retrieval.retriever import InMemoryRetriever


class FakeEmbeddingProvider:
    """Return predefined embeddings for deterministic retrieval tests."""

    def __init__(self, embeddings: dict[str, Sequence[float]]) -> None:
        self.embeddings = embeddings

    def embed(
        self,
        text: str,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> Sequence[float]:
        del task_type
        return self.embeddings[text]


def test_retriever_ranks_documents_by_similarity() -> None:
    documents = [
        Document(id="a", content="Document A", source="a.txt"),
        Document(id="b", content="Document B", source="b.txt"),
    ]

    provider = FakeEmbeddingProvider(
        {
            "query": [1.0, 0.0],
        }
    )

    retriever = InMemoryRetriever(
        embedding_provider=provider,
        documents=documents,
        embeddings=[
            [1.0, 0.0],
            [0.0, 1.0],
        ],
    )

    results = retriever.retrieve("query", top_k=2)

    assert [result.document.id for result in results] == ["a", "b"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0)


def test_retriever_limits_results_to_top_k() -> None:
    documents = [
        Document(id="a", content="A", source="a.txt"),
        Document(id="b", content="B", source="b.txt"),
        Document(id="c", content="C", source="c.txt"),
    ]

    provider = FakeEmbeddingProvider({"query": [1.0, 0.0]})

    retriever = InMemoryRetriever(
        embedding_provider=provider,
        documents=documents,
        embeddings=[
            [1.0, 0.0],
            [0.5, 0.5],
            [0.0, 1.0],
        ],
    )

    results = retriever.retrieve("query", top_k=2)

    assert len(results) == 2
    assert [result.document.id for result in results] == ["a", "b"]


def test_retriever_rejects_mismatched_documents_and_embeddings() -> None:
    document = Document(id="a", content="A", source="a.txt")

    provider = FakeEmbeddingProvider({"query": [1.0, 0.0]})

    with pytest.raises(ValueError, match="same length"):
        InMemoryRetriever(
            embedding_provider=provider,
            documents=[document],
            embeddings=[],
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_retriever_rejects_invalid_top_k(top_k: int) -> None:
    provider = FakeEmbeddingProvider({"query": [1.0, 0.0]})

    with pytest.raises(ValueError, match="top_k"):
        InMemoryRetriever(
            embedding_provider=provider,
            documents=[],
            embeddings=[],
        ).retrieve("query", top_k=top_k)


def test_retriever_rejects_inconsistent_embedding_dimensions() -> None:
    documents = [
        Document(id="a", content="A", source="a.txt"),
        Document(id="b", content="B", source="b.txt"),
    ]

    provider = FakeEmbeddingProvider({"query": [1.0, 0.0]})

    with pytest.raises(ValueError, match="same dimensions"):
        InMemoryRetriever(
            embedding_provider=provider,
            documents=documents,
            embeddings=[
                [1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )


def test_retriever_returns_empty_results_when_no_documents_are_indexed() -> None:
    provider = FakeEmbeddingProvider({"query": [1.0, 0.0]})

    retriever = InMemoryRetriever(
        embedding_provider=provider,
        documents=[],
        embeddings=[],
    )

    assert retriever.retrieve("query") == []
