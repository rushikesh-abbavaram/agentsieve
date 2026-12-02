from pathlib import Path

from agentsieve.ingestion.corpus import DirectoryCorpusLoader


def test_directory_corpus_loader_loads_text_documents(
    tmp_path: Path,
) -> None:
    (tmp_path / "b.txt").write_text(
        "Document B",
        encoding="utf-8",
    )
    (tmp_path / "a.txt").write_text(
        "Document A",
        encoding="utf-8",
    )

    loader = DirectoryCorpusLoader(tmp_path)

    documents = list(loader.load())

    assert [document.id for document in documents] == ["a", "b"]
    assert [document.content for document in documents] == [
        "Document A",
        "Document B",
    ]


def test_directory_corpus_loader_ignores_non_text_files(
    tmp_path: Path,
) -> None:
    (tmp_path / "document.txt").write_text(
        "FastAPI",
        encoding="utf-8",
    )
    (tmp_path / "ignored.md").write_text(
        "Ignore me",
        encoding="utf-8",
    )

    loader = DirectoryCorpusLoader(tmp_path)

    documents = list(loader.load())

    assert len(documents) == 1
    assert documents[0].id == "document"
