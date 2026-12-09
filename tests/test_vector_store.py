"""Tests for database.vector_store, using temporary folders and fake vectors."""

import subprocess
import sys
from pathlib import Path

import chromadb
import pytest
from chromadb.api.models.Collection import Collection

from database import vector_store
from database.vector_store import (
    add_documents,
    delete_document,
    get_document_chunks,
    list_documents,
    search_documents,
)
from document_processing import embedder
from document_processing.embedder import EmbeddedChunk

# Each direction stands for a topic, so expected matches are obvious.
CATS = [1.0, 0.0, 0.0]
CARS = [0.0, 1.0, 0.0]
RAIN = [0.0, 0.0, 1.0]
QUERIES = {"cats": CATS, "cars": CARS, "rain": RAIN}


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace the real model and record which texts were embedded."""
    embedded: list[str] = []

    def fake_embed_chunks(chunks: list[dict]) -> list[dict]:
        embedded.extend(chunk["text"] for chunk in chunks)
        return [
            {**chunk, "embedding": QUERIES[chunk["text"]]} for chunk in chunks
        ]

    monkeypatch.setattr(vector_store, "embed_chunks", fake_embed_chunks)
    return embedded


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "chroma"


def make_chunk(
    index: int,
    text: str,
    embedding: list[float],
    document_id: str = "doc-a",
    page_number: int = 1,
) -> EmbeddedChunk:
    return {
        "document_id": document_id,
        "document_name": f"{document_id}.pdf",
        "page_number": page_number,
        "chunk_index": index,
        "text": text,
        "embedding": embedding,
    }


def stored_records(db: Path) -> dict[str, str]:
    """Return every stored record as {record ID: text}."""
    client = chromadb.PersistentClient(
        path=str(db),
        settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
    records = client.get_collection("research_documents").get()
    return dict(zip(records["ids"], records["documents"]))


def test_adds_chunks_with_deterministic_ids(db: Path) -> None:
    count = add_documents(
        [make_chunk(0, "About cats", CATS), make_chunk(1, "About cars", CARS)],
        db_path=db,
    )

    assert count == 2
    assert stored_records(db) == {
        "doc-a:0": "About cats",
        "doc-a:1": "About cars",
    }


def test_search_returns_most_relevant_first(
    db: Path, fake_embedder: list[str]
) -> None:
    add_documents(
        [
            make_chunk(0, "About cats", CATS),
            make_chunk(1, "About cars", CARS),
            make_chunk(2, "Cars and a few cats", [0.4, 0.9, 0.0]),
        ],
        db_path=db,
    )

    results = search_documents("cars", top_k=2, db_path=db)

    assert [result["text"] for result in results] == [
        "About cars",
        "Cars and a few cats",
    ]
    assert results[0]["distance"] == pytest.approx(0.0, abs=1e-5)
    assert results[0]["distance"] < results[1]["distance"]
    assert fake_embedder == ["cars"]


def test_search_preserves_text_and_metadata(db: Path) -> None:
    chunk = make_chunk(7, "  Exact text\nkept ", CATS, page_number=12)
    add_documents([chunk], db_path=db)

    [result] = search_documents("cats", db_path=db)

    expected = {key: value for key, value in chunk.items() if key != "embedding"}
    assert result == {**expected, "distance": result["distance"]}


def test_collection_uses_cosine_distance(db: Path) -> None:
    # Same direction, different length: cosine says identical, l2 would not.
    add_documents([make_chunk(0, "Long vector", [10.0, 0.0, 0.0])], db_path=db)

    [result] = search_documents("cats", db_path=db)
    collection, _ = vector_store._open_collection(db)

    assert collection.configuration["hnsw"]["space"] == "cosine"
    assert result["distance"] == pytest.approx(0.0, abs=1e-5)


def test_rejects_existing_non_cosine_collection(db: Path) -> None:
    client = chromadb.PersistentClient(
        path=str(db),
        settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
    client.create_collection("research_documents", embedding_function=None)

    with pytest.raises(RuntimeError, match="cosine"):
        add_documents([make_chunk(0, "About cats", CATS)], db_path=db)


def test_adding_again_does_not_duplicate(db: Path) -> None:
    chunks = [make_chunk(0, "About cats", CATS)]

    add_documents(chunks, db_path=db)
    add_documents(chunks, db_path=db)

    assert stored_records(db) == {"doc-a:0": "About cats"}


def test_replacement_updates_text_and_removes_leftovers(db: Path) -> None:
    add_documents(
        [make_chunk(i, f"old {i}", CATS) for i in range(3)], db_path=db
    )

    add_documents([make_chunk(0, "new 0", CARS)], db_path=db)

    assert stored_records(db) == {"doc-a:0": "new 0"}


def test_documents_stay_separate(db: Path) -> None:
    other = make_chunk(0, "Other document", RAIN, document_id="doc-b")
    add_documents([make_chunk(0, "First", CATS), other], db_path=db)

    add_documents([make_chunk(0, "First, revised", CATS)], db_path=db)

    assert stored_records(db) == {
        "doc-a:0": "First, revised",
        "doc-b:0": "Other document",
    }


@pytest.mark.parametrize("failing_method", ["upsert", "delete"])
def test_failed_replacement_restores_old_chunks(
    db: Path, monkeypatch: pytest.MonkeyPatch, failing_method: str
) -> None:
    add_documents(
        [make_chunk(i, f"old {i}", CATS) for i in range(3)], db_path=db
    )
    before = stored_records(db)
    real_method = getattr(Collection, failing_method)
    calls = []

    def fail_once(self: Collection, **kwargs: object) -> None:
        calls.append(kwargs)
        if len(calls) > 1:
            return real_method(self, **kwargs)
        if failing_method == "upsert":
            # Write only the first record, to imitate a half-finished save.
            real_method(self, **{k: v[:1] for k, v in kwargs.items()})
        raise OSError("disk problem")

    monkeypatch.setattr(Collection, failing_method, fail_once)

    # Indexes 0 and 3: one overwrites an old record, one is brand new.
    with pytest.raises(OSError, match="disk problem"):
        add_documents(
            [make_chunk(0, "new 0", CARS), make_chunk(3, "new 3", CARS)],
            db_path=db,
        )

    assert stored_records(db) == before


def test_wrong_embedding_size_keeps_old_chunks(db: Path) -> None:
    add_documents([make_chunk(0, "old", CATS)], db_path=db)

    with pytest.raises(Exception, match="dimension"):
        add_documents([make_chunk(0, "new", [1.0, 0.0])], db_path=db)

    assert stored_records(db) == {"doc-a:0": "old"}


def test_large_input_is_written_in_batches(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = vector_store._open_collection
    monkeypatch.setattr(
        vector_store, "_open_collection", lambda path: (real_open(path)[0], 2)
    )

    add_documents(
        [make_chunk(i, f"text {i}", CATS) for i in range(5)], db_path=db
    )

    assert len(stored_records(db)) == 5


def test_empty_input_creates_nothing(db: Path) -> None:
    assert add_documents([], db_path=db) == 0
    assert not db.exists()


def test_search_of_empty_database_skips_embedding(
    db: Path, fake_embedder: list[str]
) -> None:
    assert search_documents("cats", db_path=db) == []
    assert fake_embedder == []


def test_top_k_larger_than_stored(db: Path) -> None:
    add_documents([make_chunk(0, "About cats", CATS)], db_path=db)

    assert len(search_documents("cats", top_k=50, db_path=db)) == 1


@pytest.mark.parametrize(
    ("query", "top_k"),
    [("", 5), ("  ", 5), (None, 5), ("cats", 0), ("cats", -1),
     ("cats", 1.5), ("cats", True)],
)
def test_invalid_search_requests(
    db: Path, query: object, top_k: object
) -> None:
    with pytest.raises(ValueError):
        search_documents(query, top_k=top_k, db_path=db)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("text", " "),
        ("document_id", ""),
        ("document_name", None),
        ("page_number", 0),
        ("chunk_index", -1),
        ("embedding", []),
        ("embedding", [float("nan"), 0.0, 0.0]),
        ("embedding", ["a", "b", "c"]),
    ],
)
def test_invalid_chunk_saves_nothing(
    db: Path, field: str, value: object
) -> None:
    good = make_chunk(0, "Good", CATS)
    bad = {**make_chunk(1, "Bad", CATS), field: value}

    with pytest.raises(ValueError):
        add_documents([good, bad], db_path=db)

    assert not db.exists()


def test_repeated_chunk_index_is_rejected(db: Path) -> None:
    with pytest.raises(ValueError, match="share"):
        add_documents(
            [make_chunk(0, "One", CATS), make_chunk(0, "Two", CARS)],
            db_path=db,
        )


def test_data_persists_for_a_new_process(db: Path) -> None:
    add_documents([make_chunk(0, "Saved to disk", CATS)], db_path=db)
    script = (
        "import sys; from database import vector_store as v; "
        "print(v._open_collection(sys.argv[1])[0].count())"
    )

    output = subprocess.run(
        [sys.executable, "-c", script, str(db)],
        cwd=vector_store.DEFAULT_DB_PATH.parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    assert output.strip() == "1"


def test_default_path_is_in_project_root() -> None:
    root = Path(__file__).resolve().parent.parent

    assert vector_store.DEFAULT_DB_PATH == root / "chroma_db"


def full_records(db: Path, document_id: str) -> dict:
    """Return everything stored for one document, keyed by record ID."""
    collection, _ = vector_store._open_collection(db)
    records = collection.get(
        where={"document_id": document_id},
        include=["documents", "metadatas", "embeddings"],
    )
    return {
        record_id: (text, metadata, embedding.tolist())
        for record_id, text, metadata, embedding in zip(
            records["ids"],
            records["documents"],
            records["metadatas"],
            records["embeddings"],
        )
    }


def make_document(
    document_id: str, chunk_count: int, name: str | None = None
) -> list[EmbeddedChunk]:
    chunks = [
        make_chunk(i, f"{document_id} text {i}", CATS, document_id=document_id)
        for i in range(chunk_count)
    ]
    if name:
        for chunk in chunks:
            chunk["document_name"] = name
    return chunks


def summary(document_id: str, name: str, chunk_count: int) -> dict:
    return {
        "document_id": document_id,
        "document_name": name,
        "chunk_count": chunk_count,
    }


def test_list_empty_database(db: Path) -> None:
    assert list_documents(db_path=db) == []


def test_list_counts_and_sorts_by_name_then_id(db: Path) -> None:
    add_documents(
        make_document("z-id", 3, "alpha.pdf")
        + make_document("b-id", 1, "same.pdf")
        + make_document("a-id", 2, "same.pdf"),
        db_path=db,
    )

    assert list_documents(db_path=db) == [
        summary("z-id", "alpha.pdf", 3),
        summary("a-id", "same.pdf", 2),  # Same filename, separate entries.
        summary("b-id", "same.pdf", 1),
    ]


def test_list_after_adding_again_under_a_new_name(db: Path) -> None:
    add_documents(make_document("doc-a", 3, "old.pdf"), db_path=db)

    add_documents(make_document("doc-a", 3, "new.pdf"), db_path=db)

    assert list_documents(db_path=db) == [summary("doc-a", "new.pdf", 3)]


def test_list_takes_name_from_lowest_chunk_index(db: Path) -> None:
    # Mixed names can only happen after an interrupted write.
    chunks = [
        make_chunk(index, f"text {index}", CATS) for index in (5, 2, 9)
    ]
    for chunk, name in zip(chunks, ["five.pdf", "two.pdf", "nine.pdf"]):
        chunk["document_name"] = name
    add_documents(chunks, db_path=db)

    assert list_documents(db_path=db) == [summary("doc-a", "two.pdf", 3)]


def test_list_reads_metadata_only_in_pages(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_documents(
        make_document("doc-a", 5) + make_document("doc-b", 2), db_path=db
    )
    real_open = vector_store._open_collection
    monkeypatch.setattr(
        vector_store, "_open_collection", lambda path: (real_open(path)[0], 2)
    )
    real_get = Collection.get
    requests: list[dict] = []

    def recording_get(self: Collection, **kwargs: object) -> dict:
        requests.append(kwargs)
        return real_get(self, **kwargs)

    monkeypatch.setattr(Collection, "get", recording_get)

    result = list_documents(db_path=db)

    assert result == [
        summary("doc-a", "doc-a.pdf", 5),
        summary("doc-b", "doc-b.pdf", 2),
    ]
    assert [request["offset"] for request in requests] == [0, 2, 4, 6, 7]
    assert all(request["limit"] == 2 for request in requests)
    assert all(request["include"] == ["metadatas"] for request in requests)


def test_delete_leaves_other_documents_unchanged(db: Path) -> None:
    add_documents(
        make_document("doc-a", 3) + make_document("doc-b", 2), db_path=db
    )
    before = full_records(db, "doc-b")

    assert delete_document("doc-a", db_path=db) == 3

    assert full_records(db, "doc-a") == {}
    assert full_records(db, "doc-b") == before


@pytest.mark.parametrize("target", ["ab", "abc", "AB"])
def test_delete_matches_similar_ids_exactly(db: Path, target: str) -> None:
    ids = ["ab", "abc", "AB"]
    add_documents(
        [chunk for i in ids for chunk in make_document(i, 2)], db_path=db
    )

    assert delete_document(target, db_path=db) == 2

    remaining = {d["document_id"] for d in list_documents(db_path=db)}
    assert remaining == set(ids) - {target}


@pytest.mark.parametrize("unknown", ["a", "Ab", "ab ", " ab", "ab:0", "zzz"])
def test_delete_unknown_id_changes_nothing(db: Path, unknown: str) -> None:
    add_documents(make_document("ab", 2), db_path=db)

    assert delete_document(unknown, db_path=db) == 0

    assert list_documents(db_path=db) == [summary("ab", "ab.pdf", 2)]


def test_delete_does_not_strip_a_valid_id(db: Path) -> None:
    add_documents(
        make_document("ab", 1) + make_document(" ab ", 1), db_path=db
    )

    assert delete_document(" ab ", db_path=db) == 1

    assert [d["document_id"] for d in list_documents(db_path=db)] == ["ab"]


def test_delete_twice_and_on_empty_database(db: Path) -> None:
    assert delete_document("doc-a", db_path=db) == 0
    add_documents(make_document("doc-a", 2), db_path=db)

    assert delete_document("doc-a", db_path=db) == 2
    assert delete_document("doc-a", db_path=db) == 0


@pytest.mark.parametrize("bad_id", [None, "", "  \n ", 123, ["doc-a"]])
def test_delete_rejects_invalid_id(db: Path, bad_id: object) -> None:
    add_documents(make_document("doc-a", 2), db_path=db)

    with pytest.raises(ValueError, match="document_id"):
        delete_document(bad_id, db_path=db)

    assert list_documents(db_path=db) == [summary("doc-a", "doc-a.pdf", 2)]


def test_deleted_document_disappears_from_list_and_search(db: Path) -> None:
    add_documents(
        make_document("doc-a", 2) + make_document("doc-b", 1), db_path=db
    )

    delete_document("doc-a", db_path=db)

    assert [d["document_id"] for d in list_documents(db_path=db)] == ["doc-b"]
    results = search_documents("cats", top_k=10, db_path=db)
    assert [result["document_id"] for result in results] == ["doc-b"]


def test_management_does_not_load_the_model(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_documents(make_document("doc-a", 2), db_path=db)

    def forbidden(*args: object) -> None:
        pytest.fail("The embedding model must not be used.")

    monkeypatch.setattr(vector_store, "embed_chunks", forbidden)
    monkeypatch.setattr(embedder, "_load_model", forbidden)

    list_documents(db_path=db)
    delete_document("doc-a", db_path=db)


def test_filter_returns_only_that_document(db: Path) -> None:
    add_documents(
        [
            make_chunk(0, "Close match", CATS, document_id="near"),
            make_chunk(0, "Far match", CARS, document_id="far"),
            make_chunk(1, "Farther match", [-1.0, 0.0, 0.0], document_id="far"),
        ],
        db_path=db,
    )

    # top_k is larger than the document, and a closer chunk exists elsewhere.
    results = search_documents("cats", top_k=10, db_path=db, document_id="far")

    assert [r["text"] for r in results] == ["Far match", "Farther match"]
    assert results[0]["distance"] < results[1]["distance"]


def test_without_filter_search_is_global(db: Path) -> None:
    add_documents(
        make_document("doc-a", 2) + make_document("doc-b", 2), db_path=db
    )

    results = search_documents("cats", top_k=10, db_path=db, document_id=None)

    assert results == search_documents("cats", top_k=10, db_path=db)
    assert {r["document_id"] for r in results} == {"doc-a", "doc-b"}


@pytest.mark.parametrize("target", ["ab", "abc", "AB"])
def test_filter_matches_similar_ids_exactly(db: Path, target: str) -> None:
    add_documents(
        [c for i in ("ab", "abc", "AB") for c in make_document(i, 2)],
        db_path=db,
    )

    results = search_documents(
        "cats", top_k=10, db_path=db, document_id=target
    )

    assert [r["document_id"] for r in results] == [target, target]


@pytest.mark.parametrize("unknown", ["a", "Ab", "ab ", "zzz"])
def test_filter_with_unknown_id_returns_empty(db: Path, unknown: str) -> None:
    add_documents(make_document("ab", 2), db_path=db)

    assert search_documents("cats", db_path=db, document_id=unknown) == []


@pytest.mark.parametrize("bad_id", ["", "  ", 123, ["ab"]])
def test_filter_rejects_invalid_id(
    db: Path, fake_embedder: list[str], bad_id: object
) -> None:
    with pytest.raises(ValueError, match="document_id"):
        search_documents("cats", db_path=db, document_id=bad_id)

    assert fake_embedder == []
    assert not db.exists()


def without_embedding(chunk: EmbeddedChunk) -> dict:
    return {key: value for key, value in chunk.items() if key != "embedding"}


def test_get_chunks_sorted_by_numeric_index(db: Path) -> None:
    # 10 would sort before 2 if indexes or record IDs were compared as text.
    for_insert = [make_chunk(i, f"text {i}", CATS) for i in (10, 2, 0, 1)]
    add_documents(for_insert, db_path=db)

    chunks = get_document_chunks("doc-a", db_path=db)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2, 10]


def test_get_chunks_preserves_text_and_metadata(db: Path) -> None:
    originals = [
        make_chunk(0, "  Exact text\nkept ", CATS, page_number=3),
        make_chunk(1, "Unicode: χ² = 57.4", CARS, page_number=12),
    ]
    add_documents(originals, db_path=db)

    chunks = get_document_chunks("doc-a", db_path=db)

    assert chunks == [without_embedding(chunk) for chunk in originals]


@pytest.mark.parametrize("target", ["ab", "abc", "AB"])
def test_get_chunks_matches_exact_document(db: Path, target: str) -> None:
    add_documents(
        [c for i in ("ab", "abc", "AB") for c in make_document(i, 2)],
        db_path=db,
    )

    chunks = get_document_chunks(target, db_path=db)

    assert chunks == [without_embedding(c) for c in make_document(target, 2)]


@pytest.mark.parametrize("unknown", ["a", "Ab", "ab ", "ab:0", "zzz"])
def test_get_chunks_unknown_id(db: Path, unknown: str) -> None:
    add_documents(make_document("ab", 2), db_path=db)

    assert get_document_chunks(unknown, db_path=db) == []


def test_get_chunks_from_empty_database(db: Path) -> None:
    assert get_document_chunks("doc-a", db_path=db) == []


@pytest.mark.parametrize("bad_id", [None, "", "  \n ", 123, ["doc-a"]])
def test_get_chunks_rejects_invalid_id(db: Path, bad_id: object) -> None:
    with pytest.raises(ValueError, match="document_id"):
        get_document_chunks(bad_id, db_path=db)

    assert not db.exists()


def test_get_chunks_reads_every_page(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_documents(
        make_document("doc-a", 5) + make_document("doc-b", 3), db_path=db
    )
    real_open = vector_store._open_collection
    monkeypatch.setattr(
        vector_store, "_open_collection", lambda path: (real_open(path)[0], 2)
    )

    chunks = get_document_chunks("doc-a", db_path=db)

    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2, 3, 4]
    assert {chunk["document_id"] for chunk in chunks} == {"doc-a"}


def test_get_chunks_does_not_embed(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_documents(make_document("doc-a", 2), db_path=db)

    def forbidden(*args: object) -> None:
        pytest.fail("The embedding model must not be used.")

    monkeypatch.setattr(vector_store, "embed_chunks", forbidden)
    monkeypatch.setattr(embedder, "_load_model", forbidden)

    assert len(get_document_chunks("doc-a", db_path=db)) == 2
