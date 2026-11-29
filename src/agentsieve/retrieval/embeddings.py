"""Embedding interfaces and implementations."""

from collections.abc import Sequence
from typing import Protocol


class EmbeddingProvider(Protocol):
    """Protocol implemented by embedding providers."""

    def embed(self, text: str) -> Sequence[float]:
        """Generate an embedding vector for text."""
        ...


class DeterministicEmbeddingProvider:
    """Generate deterministic test embeddings without external API calls."""

    def __init__(self, dimensions: int = 8) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero.")

        self.dimensions = dimensions

    def embed(self, text: str) -> Sequence[float]:
        """Generate a deterministic test vector from text."""
        values = [0.0] * self.dimensions

        for index, character in enumerate(text.encode("utf-8")):
            values[index % self.dimensions] += float(character)

        magnitude = sum(value * value for value in values) ** 0.5

        if magnitude == 0:
            return values

        return [value / magnitude for value in values]
