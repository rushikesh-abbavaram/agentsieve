import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from agentsieve.ingestion.chunking import FixedSizeChunker
from agentsieve.ingestion.corpus import DirectoryCorpusLoader
from agentsieve.retrieval.embeddings import GeminiEmbeddingProvider
from agentsieve.retrieval.pipeline import RetrievalPipeline

load_dotenv()


@pytest.mark.integration
def test_gemini_retrieval_returns_relevant_fastapi_document() -> None:
    if not os.getenv("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY is not configured.")

    corpus_path = Path("data/fastapi_docs")

    pipeline = RetrievalPipeline(
        loader=DirectoryCorpusLoader(corpus_path),
        chunker=FixedSizeChunker(
            chunk_size=1000,
            chunk_overlap=100,
        ),
        embedding_provider=GeminiEmbeddingProvider(),
    )

    pipeline.build()

    results = pipeline.retrieve(
        "How does FastAPI dependency injection work?",
        top_k=3,
    )

    assert results
    assert any("dependency" in result.document.content.lower() for result in results)
