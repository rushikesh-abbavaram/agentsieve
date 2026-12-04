"""End-to-end RAG pipeline orchestration."""

from agentsieve.generation.answer import RAGAnswer, RAGAnswerGenerator
from agentsieve.retrieval.pipeline import RetrievalPipeline


class RAGPipeline:
    """Coordinate document retrieval and grounded answer generation."""

    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        answer_generator: RAGAnswerGenerator,
    ) -> None:
        """Initialize the RAG pipeline with retrieval and generation components."""
        self.retrieval_pipeline = retrieval_pipeline
        self.answer_generator = answer_generator

    def answer(self, question: str, top_k: int = 5) -> RAGAnswer:
        """Retrieve relevant documents and generate a grounded answer."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        retrieved_documents = self.retrieval_pipeline.retrieve(
            question,
            top_k=top_k,
        )

        return self.answer_generator.generate(
            question=question,
            documents=retrieved_documents,
        )
