"""Utilities for loading a directory of documents."""

from collections.abc import Iterable
from pathlib import Path

from agentsieve.ingestion.documents import Document
from agentsieve.ingestion.loaders import TextFileLoader


class DirectoryCorpusLoader:
    """Load all text documents from a directory."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def load(self) -> Iterable[Document]:
        """Load all .txt files from the configured directory."""
        for path in sorted(self.directory.glob("*.txt")):
            yield from TextFileLoader(path).load()
