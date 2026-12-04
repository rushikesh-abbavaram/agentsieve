"""Unit tests for grounded RAG answer generation."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentsieve.generation.answer import RAGAnswerGenerator
from agentsieve.ingestion.documents import Document
from agentsieve.retrieval.retriever import RetrievedDocument


def create_retrieved_documents() -> list[RetrievedDocument]:
    """Create sample retrieved documents for testing."""

    return [
        RetrievedDocument(
            document=Document(
                id="dependencies",
                content="FastAPI uses Depends() for dependency injection.",
                source="https://fastapi.tiangolo.com/tutorial/dependencies/",
            ),
            score=0.95,
        ),
        RetrievedDocument(
            document=Document(
                id="path_parameters",
                content="FastAPI supports path parameters in route definitions.",
                source="https://fastapi.tiangolo.com/tutorial/path-params/",
            ),
            score=0.82,
        ),
    ]


def test_generates_answer_from_retrieved_documents() -> None:
    """The generator should return the model's response."""

    model = FakeListChatModel(responses=["FastAPI uses Depends() to inject dependencies."])

    generator = RAGAnswerGenerator(model)
    documents = create_retrieved_documents()

    result = generator.generate(
        question="How does dependency injection work?",
        documents=documents,
    )

    assert result.answer == ("FastAPI uses Depends() to inject dependencies.")
    assert result.sources == tuple(documents)


def test_returns_fallback_when_no_documents_are_retrieved() -> None:
    """The generator should not invoke the model without context."""

    model = FakeListChatModel(responses=["This should not be returned."])

    generator = RAGAnswerGenerator(model)

    result = generator.generate(
        question="How does FastAPI work?",
        documents=[],
    )

    assert result.answer == ("I don't have enough information to answer this question.")
    assert result.sources == ()


def test_rejects_empty_question() -> None:
    model = FakeListChatModel(responses=["Unused response"])
    generator = RAGAnswerGenerator(model)

    with pytest.raises(ValueError, match="Question cannot be empty."):
        generator.generate(question="  ", documents=[])


def test_includes_retrieved_context_and_question_in_prompt() -> None:
    """The prompt should contain the question and retrieved document context."""

    model = FakeListChatModel(responses=["Test answer"])
    generator = RAGAnswerGenerator(model)

    documents = create_retrieved_documents()

    prompt_value = generator.prompt.invoke(
        {
            "context": generator._build_context(documents),
            "question": "How does dependency injection work?",
        }
    )

    messages = prompt_value.to_messages()
    prompt_text = "\n".join(message.content for message in messages)

    assert "How does dependency injection work?" in prompt_text
    assert "FastAPI uses Depends()" in prompt_text
    assert "dependencies" in prompt_text
    assert "path_parameters" in prompt_text
