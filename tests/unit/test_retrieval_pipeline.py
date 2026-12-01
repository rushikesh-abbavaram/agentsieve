from collections.abc import Iterable, Sequence

import pytest

from agentsieve.ingestion.documents import Document
from agentsieve.retrieval.pipeline import RetrievalPipeline


class FakeDocumentLoader:
    """Return predefined documents for retrieval pipeline tests."""

    def __init__(self, documents: Sequence[Document]) -> None:
        self.documents = documents

    def load(self) -> Iterable[Document]:
        yield from self.documents


class FakeDocumentChunker:
    """Return predefined chunks for retrieval pipeline tests."""

    def chunk(self, document: Document) -> Iterable[Document]:
        yield Document(
            id=f"{document.id}-chunk",
            content=f"{document.content} chunk",
            source=document.source,
            metadata={"chunked": True},
        )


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


def test_pipeline_builds_index_from_loaded_documents() -> None:
    document = Document(
        id="doc-1",
        content="FastAPI documentation",
        source="fastapi.txt",
    )

    loader = FakeDocumentLoader([document])
    chunker = FakeDocumentChunker()

    embedding_provider = FakeEmbeddingProvider(
        {
            "FastAPI documentation chunk": [1.0, 0.0],
            "query": [1.0, 0.0],
        }
    )

    pipeline = RetrievalPipeline(
        loader=loader,
        chunker=chunker,
        embedding_provider=embedding_provider,
    )

    pipeline.build()

    results = pipeline.retrieve("query", top_k=1)

    assert len(results) == 1
    assert results[0].document.id == "doc-1-chunk"
    assert results[0].document.content == "FastAPI documentation chunk"
    assert results[0].score == 1.0


def test_pipeline_rejects_retrieval_before_build() -> None:
    pipeline = RetrievalPipeline(
        loader=FakeDocumentLoader([]),
        chunker=FakeDocumentChunker(),
        embedding_provider=FakeEmbeddingProvider({}),
    )

    with pytest.raises(
        RuntimeError,
        match="Retrieval pipeline must be built before retrieval",
    ):
        pipeline.retrieve("query")


def test_pipeline_returns_empty_results_when_no_documents_are_loaded() -> None:
    pipeline = RetrievalPipeline(
        loader=FakeDocumentLoader([]),
        chunker=FakeDocumentChunker(),
        embedding_provider=FakeEmbeddingProvider({"query": [1.0, 0.0]}),
    )

    pipeline.build()

    assert pipeline.retrieve("query") == []
