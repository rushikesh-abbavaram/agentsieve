"""Unit tests for RAG pipeline orchestration."""

from unittest.mock import Mock

import pytest

from agentsieve.generation.answer import RAGAnswer, RAGAnswerGenerator
from agentsieve.ingestion.documents import Document
from agentsieve.rag.pipeline import RAGPipeline
from agentsieve.retrieval.pipeline import RetrievalPipeline
from agentsieve.retrieval.retriever import RetrievedDocument


def create_retrieved_documents() -> list[RetrievedDocument]:
    """Create sample retrieved documents for testing."""

    return [
        RetrievedDocument(
            document=Document(
                id="dependencies",
                content="FastAPI uses Depends() for dependency injection.",
                source="fastapi_docs/dependencies.txt",
            ),
            score=0.95,
        )
    ]


def create_pipeline() -> tuple[RAGPipeline, Mock, Mock]:
    """Create a RAG pipeline with mocked dependencies."""

    retrieval_pipeline = Mock(spec=RetrievalPipeline)
    answer_generator = Mock(spec=RAGAnswerGenerator)

    pipeline = RAGPipeline(
        retrieval_pipeline=retrieval_pipeline,
        answer_generator=answer_generator,
    )

    return pipeline, retrieval_pipeline, answer_generator


def test_generates_answer_using_retrieved_documents() -> None:
    """The pipeline should retrieve documents and generate an answer."""

    pipeline, retrieval, generator = create_pipeline()

    documents = create_retrieved_documents()
    expected_answer = RAGAnswer(
        answer="FastAPI uses Depends() for dependency injection.",
        sources=tuple(documents),
    )

    retrieval.retrieve.return_value = documents
    generator.generate.return_value = expected_answer

    result = pipeline.answer(
        question="How does dependency injection work?",
        top_k=3,
    )

    assert result == expected_answer

    retrieval.retrieve.assert_called_once_with(
        "How does dependency injection work?",
        top_k=3,
    )

    generator.generate.assert_called_once_with(
        question="How does dependency injection work?",
        documents=documents,
    )


def test_handles_empty_retrieval_results() -> None:
    """The pipeline should pass empty retrieval results to the generator."""

    pipeline, retrieval, generator = create_pipeline()

    expected_answer = RAGAnswer(
        answer="I don't have enough information to answer this question.",
        sources=(),
    )

    retrieval.retrieve.return_value = []
    generator.generate.return_value = expected_answer

    result = pipeline.answer("How does FastAPI work?")

    assert result == expected_answer

    generator.generate.assert_called_once_with(
        question="How does FastAPI work?",
        documents=[],
    )


def test_rejects_empty_question() -> None:
    """The pipeline should reject blank questions before retrieval."""

    pipeline, retrieval, generator = create_pipeline()

    with pytest.raises(ValueError, match="Question cannot be empty."):
        pipeline.answer("   ")

    retrieval.retrieve.assert_not_called()
    generator.generate.assert_not_called()


def test_rejects_invalid_top_k() -> None:
    """The pipeline should reject non-positive top_k values."""

    pipeline, retrieval, generator = create_pipeline()

    with pytest.raises(ValueError, match="top_k must be greater than zero."):
        pipeline.answer("What is FastAPI?", top_k=0)

    retrieval.retrieve.assert_not_called()
    generator.generate.assert_not_called()


def test_uses_default_top_k() -> None:
    """The pipeline should use five documents by default."""

    pipeline, retrieval, generator = create_pipeline()

    retrieval.retrieve.return_value = []
    generator.generate.return_value = RAGAnswer(
        answer="No relevant information found.",
        sources=(),
    )

    pipeline.answer("What is FastAPI?")

    retrieval.retrieve.assert_called_once_with(
        "What is FastAPI?",
        top_k=5,
    )


def test_propagates_retrieval_errors() -> None:
    """Retrieval errors should propagate to the caller."""

    pipeline, retrieval, generator = create_pipeline()

    retrieval.retrieve.side_effect = RuntimeError("Retrieval failed.")

    with pytest.raises(RuntimeError, match="Retrieval failed."):
        pipeline.answer("What is FastAPI?")

    generator.generate.assert_not_called()
