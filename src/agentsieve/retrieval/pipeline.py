"""Retrieval pipeline for building and querying an in-memory index."""

from collections.abc import Iterable

from agentsieve.ingestion.chunking import DocumentChunker
from agentsieve.ingestion.documents import Document
from agentsieve.ingestion.loaders import DocumentLoader
from agentsieve.retrieval.embeddings import EmbeddingProvider
from agentsieve.retrieval.retriever import InMemoryRetriever, RetrievedDocument


class RetrievalPipeline:
    """Build and query an in-memory document retrieval index."""

    def __init__(
        self,
        loader: DocumentLoader,
        chunker: DocumentChunker,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        """Initialize the pipeline with ingestion and embedding components."""
        self.loader = loader
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self._retriever: InMemoryRetriever | None = None

    def build(self) -> None:
        """Load, chunk, embed, and index documents."""
        chunks = list(self._load_chunks())
        embeddings = [self.embedding_provider.embed(chunk.content) for chunk in chunks]

        self._retriever = InMemoryRetriever(
            embedding_provider=self.embedding_provider,
            documents=chunks,
            embeddings=embeddings,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedDocument]:
        """Retrieve the most relevant document chunks."""
        if self._retriever is None:
            raise RuntimeError("Retrieval pipeline must be built before retrieval.")

        return self._retriever.retrieve(query, top_k=top_k)

    def _load_chunks(self) -> Iterable[Document]:
        """Load documents and yield their chunks."""
        for document in self.loader.load():
            yield from self.chunker.chunk(document)
