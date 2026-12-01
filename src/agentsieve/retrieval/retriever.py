"""In-memory vector retrieval for document similarity search."""

from collections.abc import Sequence
from dataclasses import dataclass

from agentsieve.ingestion.documents import Document
from agentsieve.retrieval.embeddings import EmbeddingProvider


@dataclass(frozen=True)
class RetrievedDocument:
    """A document returned by retrieval together with its similarity score."""

    document: Document
    score: float


class InMemoryRetriever:
    """Retrieve documents by comparing query and document embeddings."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        documents: Sequence[Document],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Initialize the retriever with documents and their embeddings."""
        if len(documents) != len(embeddings):
            raise ValueError("documents and embeddings must have the same length.")

        if embeddings:
            embedding_dimensions = len(embeddings[0])
            if any(len(embedding) != embedding_dimensions for embedding in embeddings):
                raise ValueError("All document embeddings must have the same dimensions.")

        self.embedding_provider = embedding_provider
        self.documents = list(documents)
        self.embeddings = [list(embedding) for embedding in embeddings]

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        """Return the top-k documents ranked by embedding similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedding_provider.embed(
            query,
            task_type="RETRIEVAL_QUERY",
        )

        scored = [
            RetrievedDocument(
                document=document,
                score=self._dot_product(query_embedding, embedding),
            )
            for document, embedding in zip(
                self.documents,
                self.embeddings,
                strict=True,
            )
        ]

        scored.sort(key=lambda result: result.score, reverse=True)

        return scored[:top_k]

    @staticmethod
    def _dot_product(
        left: Sequence[float],
        right: Sequence[float],
    ) -> float:
        """Calculate the dot product of two embedding vectors."""
        if len(left) != len(right):
            raise ValueError("Embedding dimensions must match.")

        return sum(a * b for a, b in zip(left, right, strict=True))
