"""Store embedded chunks in a local ChromaDB database and search them.

ChromaDB runs inside this program and saves to a folder. No server is started.
"""

import math
from pathlib import Path
from typing import TypedDict

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings

from document_processing.chunker import Chunk
from document_processing.embedder import EmbeddedChunk, embed_chunks

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION_NAME = "research_documents"
METADATA_KEYS = ("document_id", "document_name", "page_number", "chunk_index")


class SearchResult(TypedDict):
    """A stored passage that matched a query."""

    text: str
    document_id: str
    document_name: str
    page_number: int
    chunk_index: int
    distance: float


class DocumentSummary(TypedDict):
    """One stored document and how many chunks it has."""

    document_id: str
    document_name: str
    chunk_count: int


def add_documents(
    embedded_chunks: list[EmbeddedChunk],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Save chunks, replacing any stored version of the same documents.

    Pass every chunk of a document together: stored chunks of that document
    which are not in this call are removed. Each document is replaced on its
    own, and its old chunks are restored if writing the new ones raises an
    error. This does not protect against the program being killed mid-write;
    adding the document again repairs that.

    Args:
        embedded_chunks: The result of ``embed_chunks``.
        db_path: Folder that holds the database.

    Returns:
        The number of chunks saved.

    Raises:
        ValueError: A chunk is incomplete or malformed. Nothing is saved.
    """
    if not embedded_chunks:
        return 0
    _validate_chunks(embedded_chunks)

    documents: dict[str, list[EmbeddedChunk]] = {}
    for chunk in embedded_chunks:
        documents.setdefault(chunk["document_id"], []).append(chunk)

    collection, batch_size = _open_collection(db_path)
    for document_id, chunks in documents.items():
        _replace_document(collection, document_id, chunks, batch_size)

    return len(embedded_chunks)


def search_documents(
    query: str,
    top_k: int = 5,
    db_path: str | Path = DEFAULT_DB_PATH,
    document_id: str | None = None,
) -> list[SearchResult]:
    """Find the stored passages closest in meaning to a query.

    Args:
        query: A question or phrase.
        top_k: The most results to return.
        db_path: Folder that holds the database.
        document_id: If given, search only the document with this exact ID.

    Returns:
        Matches ordered from most to least similar. A smaller cosine
        distance means more similar. Empty if nothing is stored or the
        ``document_id`` is unknown.

    Raises:
        ValueError: The query is blank, ``top_k`` is not a positive integer,
            or ``document_id`` is blank or not a string.
        RuntimeError: The embedding model could not be loaded.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    if document_id is not None:
        _validate_document_id(document_id)

    collection, _ = _open_collection(db_path)
    stored = collection.count()
    if stored == 0:
        return []

    found = collection.query(
        query_embeddings=[_embed_query(query)],
        n_results=min(top_k, stored),
        where=None if document_id is None else {"document_id": document_id},
        include=["documents", "metadatas", "distances"],
    )

    # Chroma returns one list per query; we sent one query.
    return [
        {
            "text": text,
            **{key: metadata[key] for key in METADATA_KEYS},
            "distance": distance,
        }
        for text, metadata, distance in zip(
            found["documents"][0],
            found["metadatas"][0],
            found["distances"][0],
            strict=True,
        )
    ]


def list_documents(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[DocumentSummary]:
    """List every stored document.

    Args:
        db_path: Folder that holds the database.

    Returns:
        One entry per ``document_id``, sorted by name and then ID. The name
        is taken from the document's lowest-numbered chunk. Empty if nothing
        is stored.
    """
    collection, page_size = _open_collection(db_path)
    counts: dict[str, int] = {}
    # For each document: (lowest chunk_index seen, that chunk's name).
    first_chunks: dict[str, tuple[int, str]] = {}
    offset = 0

    # Read one page of metadata at a time; text and embeddings are not loaded.
    while True:
        page = collection.get(
            include=["metadatas"], limit=page_size, offset=offset
        )
        if not page["ids"]:
            break
        for metadata in page["metadatas"]:
            document_id = metadata["document_id"]
            counts[document_id] = counts.get(document_id, 0) + 1
            candidate = (metadata["chunk_index"], metadata["document_name"])
            first_chunks[document_id] = min(
                candidate, first_chunks.get(document_id, candidate)
            )
        offset += len(page["ids"])

    documents: list[DocumentSummary] = [
        {
            "document_id": document_id,
            "document_name": first_chunks[document_id][1],
            "chunk_count": count,
        }
        for document_id, count in counts.items()
    ]
    return sorted(
        documents, key=lambda d: (d["document_name"], d["document_id"])
    )


def get_document_chunks(
    document_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[Chunk]:
    """Return every stored chunk of one document, in reading order.

    Args:
        document_id: The full ID, which must match exactly.
        db_path: Folder that holds the database.

    Returns:
        The chunks sorted by ``chunk_index``, with their stored text and
        metadata unchanged. Empty if the ID is unknown.

    Raises:
        ValueError: ``document_id`` is not a non-blank string.
    """
    _validate_document_id(document_id)

    collection, page_size = _open_collection(db_path)
    chunks: list[Chunk] = []

    # Read one page at a time; embeddings are not loaded.
    while True:
        page = collection.get(
            where={"document_id": document_id},
            include=["documents", "metadatas"],
            limit=page_size,
            offset=len(chunks),
        )
        if not page["ids"]:
            break
        chunks.extend(
            {"text": text, **{key: metadata[key] for key in METADATA_KEYS}}
            for text, metadata in zip(
                page["documents"], page["metadatas"], strict=True
            )
        )

    # Chroma does not promise an order, so sort here.
    return sorted(chunks, key=lambda chunk: chunk["chunk_index"])


def delete_document(
    document_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Permanently delete every stored chunk of one document.

    The ID must match exactly. The original PDF file is not touched.

    Args:
        document_id: The full ID, as returned by ``list_documents``.
        db_path: Folder that holds the database.

    Returns:
        The number of chunks deleted, which is 0 if the ID is unknown.

    Raises:
        ValueError: ``document_id`` is not a non-blank string.
    """
    _validate_document_id(document_id)

    collection, _ = _open_collection(db_path)
    return collection.delete(where={"document_id": document_id})["deleted"]


def _validate_document_id(document_id: str) -> None:
    """Reject anything that is not a non-blank string."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string.")


def _open_collection(db_path: str | Path) -> tuple[Collection, int]:
    """Open the collection and get the largest write Chroma accepts."""
    client = chromadb.PersistentClient(
        path=str(db_path),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,  # We always supply our own embeddings.
    )
    # An existing collection keeps the settings it was created with.
    if collection.configuration["hnsw"]["space"] != "cosine":
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' does not use cosine similarity."
        )
    return collection, client.get_max_batch_size()


def _validate_chunks(chunks: list[EmbeddedChunk]) -> None:
    """Reject bad input before anything in the database is changed."""
    expected_types = {
        "text": str,
        "document_id": str,
        "document_name": str,
        "page_number": int,
        "chunk_index": int,
        "embedding": list,
    }
    seen: set[tuple[str, int]] = set()
    sizes: set[int] = set()

    for chunk in chunks:
        for key, expected in expected_types.items():
            if type(chunk.get(key)) is not expected:
                raise ValueError(f"Chunk field '{key}' is missing or invalid.")
        if not chunk["text"].strip() or not chunk["document_id"].strip():
            raise ValueError("Chunk text and document_id must not be blank.")
        if chunk["page_number"] < 1 or chunk["chunk_index"] < 0:
            raise ValueError("page_number or chunk_index is out of range.")
        if not chunk["embedding"] or not all(
            isinstance(value, (int, float)) and math.isfinite(value)
            for value in chunk["embedding"]
        ):
            raise ValueError("Embedding must be a list of finite numbers.")

        key_pair = (chunk["document_id"], chunk["chunk_index"])
        if key_pair in seen:
            raise ValueError("Two chunks share a document_id and chunk_index.")
        seen.add(key_pair)
        sizes.add(len(chunk["embedding"]))

    if len(sizes) > 1:
        raise ValueError("All embeddings must have the same length.")


def _record_id(chunk: EmbeddedChunk) -> str:
    """Build the same ID every time for the same chunk."""
    return f"{chunk['document_id']}:{chunk['chunk_index']}"


def _upsert(
    collection: Collection,
    ids: list[str],
    texts: list[str],
    embeddings: list,
    metadatas: list[dict],
    batch_size: int,
) -> None:
    """Insert or update records, in batches Chroma can accept."""
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )


def _replace_document(
    collection: Collection,
    document_id: str,
    chunks: list[EmbeddedChunk],
    batch_size: int,
) -> None:
    """Write the new chunks first, then remove old ones that are left over."""
    old = collection.get(
        where={"document_id": document_id},
        include=["documents", "embeddings", "metadatas"],
    )
    new_ids = [_record_id(chunk) for chunk in chunks]

    try:
        _upsert(
            collection,
            new_ids,
            [chunk["text"] for chunk in chunks],
            [chunk["embedding"] for chunk in chunks],
            [{key: chunk[key] for key in METADATA_KEYS} for chunk in chunks],
            batch_size,
        )
        stale_ids = sorted(set(old["ids"]) - set(new_ids))
        if stale_ids:
            collection.delete(ids=stale_ids)
    except Exception:
        # Undo: remove records that are new, then put the old ones back.
        added_ids = sorted(set(new_ids) - set(old["ids"]))
        if added_ids:
            collection.delete(ids=added_ids)
        _upsert(
            collection,
            old["ids"],
            old["documents"],
            old["embeddings"],
            old["metadatas"],
            batch_size,
        )
        raise


def _embed_query(query: str) -> list[float]:
    """Embed a query with the same model used for the chunks."""
    # embed_chunks expects chunks, so wrap the query in a temporary one.
    [result] = embed_chunks(
        [
            {
                "document_id": "query",
                "document_name": "query",
                "page_number": 1,
                "chunk_index": 0,
                "text": query,
            }
        ]
    )
    return result["embedding"]
