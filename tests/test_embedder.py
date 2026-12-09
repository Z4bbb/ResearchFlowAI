"""Tests for document_processing.embedder, using a fake model."""

import sys
from collections.abc import Iterator
from copy import deepcopy
from types import ModuleType

import numpy as np
import pytest

from document_processing import embedder
from document_processing.chunker import Chunk


class FakeModel:
    """Stand-in for SentenceTransformer: no downloads, predictable output."""

    instances: list["FakeModel"] = []
    max_seq_length = 6

    def __init__(self, name: str, device: str) -> None:
        self.name = name
        self.device = device
        self.encoded_batches: list[list[str]] = []
        FakeModel.instances.append(self)

    def encode(self, texts: list[str], show_progress_bar: bool) -> np.ndarray:
        self.encoded_batches.append(texts)
        # Each vector is filled with its text's length, to check matching.
        return np.array(
            [[len(text)] * 384 for text in texts], dtype=np.float32
        )

    def tokenizer(
        self, text: str, truncation: bool, verbose: bool
    ) -> dict[str, list[int]]:
        # One token per word, plus two special tokens.
        return {"input_ids": [0] * (len(text.split()) + 2)}


@pytest.fixture(autouse=True)
def fake_library(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Replace the real library for every test and reset the model cache."""
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeModel.instances = []
    embedder._load_model.cache_clear()
    yield
    embedder._load_model.cache_clear()


def make_chunk(index: int, text: str, page_number: int = 1) -> Chunk:
    return {
        "document_id": "test-document-id",
        "document_name": "paper.pdf",
        "page_number": page_number,
        "chunk_index": index,
        "text": text,
    }


def test_empty_input_does_not_load_the_model() -> None:
    assert embedder.embed_chunks([]) == []
    assert embedder.count_tokens([]) == []
    assert FakeModel.instances == []


def test_generates_a_384_dimension_embedding() -> None:
    [result] = embedder.embed_chunks([make_chunk(0, "hello")])

    assert len(result["embedding"]) == 384
    assert all(isinstance(value, float) for value in result["embedding"])


def test_each_chunk_gets_its_own_embedding_in_order() -> None:
    chunks = [make_chunk(0, "a"), make_chunk(1, "bbb"), make_chunk(2, "cc")]

    results = embedder.embed_chunks(chunks)

    assert [result["embedding"][0] for result in results] == [1.0, 3.0, 2.0]
    assert FakeModel.instances[0].encoded_batches == [["a", "bbb", "cc"]]


def test_preserves_text_and_metadata_without_changing_input() -> None:
    chunks = [
        make_chunk(0, "  Spaced text \n", page_number=1),
        make_chunk(1, "More text", page_number=4),
    ]
    original = deepcopy(chunks)

    results = embedder.embed_chunks(chunks)

    assert chunks == original
    for chunk, result in zip(original, results, strict=True):
        assert result == {**chunk, "embedding": result["embedding"]}


def test_model_is_loaded_once_on_cpu() -> None:
    chunks = [make_chunk(0, "hello")]

    embedder.embed_chunks(chunks)
    embedder.embed_chunks(chunks)
    embedder.count_tokens(chunks)

    assert len(FakeModel.instances) == 1
    assert FakeModel.instances[0].name == embedder.MODEL_NAME
    assert FakeModel.instances[0].device == "cpu"


def test_count_tokens_flags_only_chunks_over_the_limit() -> None:
    chunks = [
        make_chunk(0, "one two three four"),  # 6 tokens: exactly the limit
        make_chunk(1, "one two three four five", page_number=2),  # 7 tokens
    ]

    reports = embedder.count_tokens(chunks)

    assert [report["token_count"] for report in reports] == [6, 7]
    assert [report["is_truncated"] for report in reports] == [False, True]
    assert reports[1]["page_number"] == 2
    assert reports[1]["chunk_index"] == 1
    assert reports[1]["character_count"] == len(chunks[1]["text"])


def test_load_failure_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str, device: str) -> None:
        raise OSError("offline")

    monkeypatch.setattr(
        sys.modules["sentence_transformers"], "SentenceTransformer", fail
    )

    with pytest.raises(RuntimeError, match="Could not load"):
        embedder.embed_chunks([make_chunk(0, "hello")])
