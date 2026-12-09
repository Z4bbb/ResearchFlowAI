"""Turn text chunks into embeddings with a local Sentence Transformers model.

Text is processed on this computer and is not sent to an external API. The
model files are downloaded from Hugging Face the first time it is loaded.

The model only reads up to its maximum token length. Anything after that is
silently left out of the embedding, although the chunk text itself is kept.
Use ``count_tokens`` to find chunks that are too long.
"""

from functools import lru_cache
from typing import TYPE_CHECKING, TypedDict

from document_processing.chunker import Chunk

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddedChunk(Chunk):
    """A chunk together with its embedding."""

    embedding: list[float]


class TokenCount(TypedDict):
    """How one chunk's length compares with the model's limit."""

    chunk_index: int
    page_number: int
    character_count: int
    token_count: int
    max_tokens: int
    is_truncated: bool


@lru_cache(maxsize=1)
def _load_model() -> "SentenceTransformer":
    """Load the model on the first call and reuse it afterwards."""
    # Imported here because it is slow and only needed when embedding.
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(MODEL_NAME, device="cpu")
    except OSError as error:
        raise RuntimeError(
            f"Could not load the embedding model '{MODEL_NAME}'. "
            "The first load needs an internet connection to download it."
        ) from error


def embed_chunks(chunks: list[Chunk]) -> list[EmbeddedChunk]:
    """Add an embedding to each chunk.

    Args:
        chunks: The result of ``chunk_document``.

    Returns:
        New dictionaries in the same order, each holding the original fields
        and an ``embedding``. The input chunks are not changed.

    Raises:
        RuntimeError: The model could not be loaded.
    """
    if not chunks:
        return []

    vectors = _load_model().encode(
        [chunk["text"] for chunk in chunks],
        show_progress_bar=False,
    )

    return [
        {**chunk, "embedding": vector.tolist()}
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]


def count_tokens(chunks: list[Chunk]) -> list[TokenCount]:
    """Report how many tokens each chunk needs.

    Counts include the special tokens the model adds to every input.

    Args:
        chunks: The result of ``chunk_document``.

    Returns:
        One report per chunk, in the same order.

    Raises:
        RuntimeError: The model could not be loaded.
    """
    if not chunks:
        return []

    model = _load_model()
    max_tokens = model.max_seq_length
    reports: list[TokenCount] = []

    for chunk in chunks:
        encoded = model.tokenizer(chunk["text"], truncation=False, verbose=False)
        token_count = len(encoded["input_ids"])
        reports.append(
            {
                "chunk_index": chunk["chunk_index"],
                "page_number": chunk["page_number"],
                "character_count": len(chunk["text"]),
                "token_count": token_count,
                "max_tokens": max_tokens,
                "is_truncated": token_count > max_tokens,
            }
        )

    return reports
