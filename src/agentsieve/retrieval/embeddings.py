"""Embedding interfaces and implementations."""

import os
from collections.abc import Sequence
from typing import Protocol

from google import genai
from google.genai import types


class EmbeddingProvider(Protocol):
    """Protocol implemented by embedding providers."""

    def embed(
        self,
        text: str,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> Sequence[float]:
        """Generate an embedding vector for text."""
        ...


class DeterministicEmbeddingProvider:
    """Generate deterministic test embeddings without external API calls."""

    def __init__(self, dimensions: int = 8) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero.")

        self.dimensions = dimensions

    def embed(
        self,
        text: str,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> Sequence[float]:
        """Generate a deterministic test vector from text."""
        values = [0.0] * self.dimensions

        for index, character in enumerate(text.encode("utf-8")):
            values[index % self.dimensions] += float(character)

        magnitude = sum(value * value for value in values) ** 0.5

        if magnitude == 0:
            return values

        return [value / magnitude for value in values]


class GeminiEmbeddingProvider:
    """Generate embeddings using Google's Gemini embedding API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        client: object | None = None,
    ) -> None:
        if output_dimensionality <= 0:
            raise ValueError("output_dimensionality must be greater than zero.")

        self.model = model
        self.output_dimensionality = output_dimensionality

        if client is not None:
            self.client = client
            return

        resolved_api_key = api_key or os.getenv("GEMINI_API_KEY")

        if not resolved_api_key:
            raise ValueError("GEMINI_API_KEY must be provided to use GeminiEmbeddingProvider.")

        self.client = genai.Client(api_key=resolved_api_key)

    def embed(
        self,
        text: str,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> Sequence[float]:
        """Generate a Gemini embedding for text."""

        response = self.client.models.embed_content(
            model=self.model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.output_dimensionality,
            ),
        )

        if not response.embeddings:
            raise RuntimeError("Gemini embedding API returned no embeddings.")

        return response.embeddings[0].values
