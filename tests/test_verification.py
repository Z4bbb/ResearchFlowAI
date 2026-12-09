"""Tests for agent.verification, using temporary databases and no model."""

from copy import deepcopy
from pathlib import Path

import pytest

from agent import rag, synthesis, verification
from agent.synthesis import NOT_STATED, PaperSummary
from agent.verification import find_quote, prepare_report, split_sentences
from database.vector_store import add_documents, get_document_chunks

SHARED_A = " shared words between one and two. "
SHARED_B = " shared words between two and three. "
TEXTS = [
    (1, "Passage one begins the story." + SHARED_A),
    (1, SHARED_A + "These people are paan vendors." + SHARED_B),
    (1, SHARED_B + "Passage three ends page one."),
    (2, "Passage four opens page two."),
    (2, "Passage five is far away."),
]


@pytest.fixture(autouse=True)
def isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on any model client or use of the real database."""

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("No model may be used.")

    monkeypatch.setattr(rag, "OpenAI", forbidden)
    monkeypatch.setattr(rag, "_ask_model", forbidden)
    real_get = verification.get_document_chunks

    def temporary_only(document_id: str, db_path: Path) -> list:
        assert db_path != verification.DEFAULT_DB_PATH
        return real_get(document_id, db_path=db_path)

    monkeypatch.setattr(verification, "get_document_chunks", temporary_only)


def store(db: Path, document_id: str, texts: list[tuple[int, str]]) -> None:
    add_documents(
        [
            {
                "document_id": document_id,
                "document_name": f"{document_id}.pdf",
                "page_number": page,
                "chunk_index": index,
                "text": text,
                "embedding": [1.0, 0.0, 0.0],
            }
            for index, (page, text) in enumerate(texts)
        ],
        db_path=db,
    )


@pytest.fixture
def db(tmp_path: Path) -> Path:
    path = tmp_path / "chroma"
    store(path, "paper", TEXTS)
    store(path, "other", [(1, "Another document entirely.")])
    return path


def make_summary(db: Path, start: int = 11, **sections: str) -> PaperSummary:
    """A summary shaped like summarize_document's, numbered from ``start``."""
    chunks = get_document_chunks("paper", db_path=db)
    return {
        "document_id": "paper",
        "document_name": "paper.pdf",
        "sections": {key: NOT_STATED for key in synthesis.SECTIONS} | sections,
        "sources": [
            {
                "reference": number,
                "document_id": "paper",
                "document_name": "paper.pdf",
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
            }
            for number, chunk in enumerate(chunks, start=start)
        ],
        "invalid_citations": [],
        "uncited_sections": [],
    }


def only_check(db: Path, sentence: str) -> dict:
    [check] = prepare_report(
        make_summary(db, key_findings=sentence), db_path=db
    )["checks"]
    return check


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One [1]. Two [2][3].", ["One [1].", "Two [2][3]."]),
        ("One. [1] Two. [2, 3]", ["One. [1]", "Two. [2, 3]"]),
        ("Is it? Yes! Done.", ["Is it?", "Yes!", "Done."]),
        ("It rose, i.e. 84% agreed [1].", None),
        ("See e.g. Dr. Mehta, who paid Rs. 150 [1].", None),
        ("He is at the M.S. University today [1].", None),
        ("Officer of ward no. 10 said so [1].", None),
        ("The road is R.C.Dutt road [1].", None),
        ("The value was 57.4 at the 0.01 level [1].", None),
        ("Called ‘hafta.’ It rose.",
         ["Called ‘hafta.’", "It rose."]),
        ("First line [1]\nSecond line [2]",
         ["First line [1]", "Second line [2]"]),
        ("   ", []),
    ],
)
def test_sentence_splitting(text: str, expected: list[str] | None) -> None:
    assert split_sentences(text) == ([text] if expected is None else expected)


def test_each_sentence_keeps_its_own_citations(db: Path) -> None:
    text = "First [11]. Second [13][14]. Third [11-12, 15]."

    checks = prepare_report(
        make_summary(db, key_findings=text), db_path=db
    )["checks"]

    assert [c["references"] for c in checks] == [
        [11],
        [13, 14],
        [11, 12, 15],
    ]
    assert [c["previous_sentence"] for c in checks] == [
        "",
        "First [11].",
        "Second [13][14].",
    ]
    assert " ".join(c["sentence"] for c in checks) == text


def test_cited_and_context_evidence_are_separate(db: Path) -> None:
    check = only_check(db, "They sell paan [12].")

    [cited] = check["cited_evidence"]
    before, after = check["context_evidence"]
    assert (cited["reference"], cited["document_id"]) == (12, "paper")
    assert (cited["page_number"], cited["chunk_index"]) == (1, 1)
    # The cited passage keeps all its text; neighbours lose what it shares.
    assert cited["text"] == TEXTS[1][1]
    assert before["text"] == "Passage one begins the story."
    assert after["text"] == "Passage three ends page one."
    joined = before["text"] + cited["text"] + after["text"]
    assert joined.count(SHARED_A) == joined.count(SHARED_B) == 1


@pytest.mark.parametrize(
    ("citation", "cited", "context"),
    [
        ("[11]", [11], [12]),  # No preceding passage.
        ("[15]", [15], [14]),  # No following passage.
        ("[13]", [13], [12, 14]),  # Context may cross a page.
        ("[11][13]", [11, 13], [12, 14]),
        ("[12][13]", [12, 13], [11, 14]),
    ],
)
def test_context_selection(
    db: Path, citation: str, cited: list[int], context: list[int]
) -> None:
    check = only_check(db, f"A claim {citation}.")

    assert [e["reference"] for e in check["cited_evidence"]] == cited
    assert [e["reference"] for e in check["context_evidence"]] == context
    everything = check["cited_evidence"] + check["context_evidence"]
    assert {e["document_id"] for e in everything} == {"paper"}


def test_overlap_between_two_cited_passages_appears_once(db: Path) -> None:
    check = only_check(db, "A claim [12][13].")

    first, second = check["cited_evidence"]
    assert (first["text"] + second["text"]).count(SHARED_B) == 1


@pytest.mark.parametrize(
    ("sentence", "invalid"),
    [
        ("No citation here.", []),
        ("Invented [99].", ["[99]"]),
        ("Reversed [13-11].", ["[13-11]"]),
        ("Words [sic].", ["[sic]"]),
        ("Zero [0].", ["[0]"]),
        ("Other paper's number [1].", ["[1]"]),
        ("Unclosed [12", ["[12"]),
    ],
)
def test_without_valid_citation_needs_context(
    db: Path, sentence: str, invalid: list[str]
) -> None:
    check = only_check(db, sentence)

    assert check["verdict"] == "needs_context"
    assert check["checked_by"] == "code"
    assert check["needs_review"] is True
    assert check["invalid_references"] == invalid
    assert check["cited_evidence"] == check["context_evidence"] == []


def test_cited_sentences_get_no_verdict(db: Path) -> None:
    report = prepare_report(
        make_summary(db, key_findings="Fine [12]. Mixed [12][99]."), db_path=db
    )

    fine, mixed = report["checks"]
    for check in (fine, mixed):
        assert check["verdict"] is None
        assert check["checked_by"] == "not_checked"
        assert check["needs_review"] is True
        assert check["quote"] == "" and check["quote_verified"] is False
    assert mixed["references"] == [12]
    assert mixed["invalid_references"] == ["[99]"]
    assert report["complete"] is False


def test_not_stated_sections_are_listed_not_verified(db: Path) -> None:
    report = prepare_report(make_summary(db), db_path=db)

    assert report["checks"] == []
    assert report["not_stated_sections"] == list(synthesis.SECTIONS)
    assert report["complete"] is True


def test_chunk_not_sent_to_the_summarizer_cannot_be_cited(
    tmp_path: Path,
) -> None:
    db = tmp_path / "chroma"
    text = "A passage long enough to be recognised as a repeat."
    store(db, "paper", [(1, text), (1, text[-30:])])

    check = prepare_report(
        make_summary(db, key_findings="Claim [12]."), db_path=db
    )["checks"][0]

    assert check["verdict"] == "needs_context"
    assert check["invalid_references"] == ["[12]"]


def test_summary_is_not_changed(db: Path) -> None:
    summary = make_summary(db, key_findings="Fine [12]. None.")
    original = deepcopy(summary)

    report = prepare_report(summary, db_path=db)
    report["checks"][0]["references"].append(999)
    report["not_stated_sections"].clear()

    assert summary == original
    assert get_document_chunks("paper", db_path=db)[1]["text"] == TEXTS[1][1]


def drop_source(s: dict) -> None:
    s["sources"].pop()


def drop_first_source(s: dict) -> None:
    s["sources"].pop(0)


def duplicate_source(s: dict) -> None:
    s["sources"].append(dict(s["sources"][-1]))


def duplicate_reference(s: dict) -> None:
    s["sources"][1]["reference"] = s["sources"][0]["reference"]


def gap(s: dict) -> None:
    s["sources"][-1]["reference"] = 99


def swap_chunks(s: dict) -> None:
    first, second = s["sources"][0], s["sources"][1]
    first["chunk_index"], second["chunk_index"] = 1, 0


def change(key: str, value: object):
    def apply(s: dict) -> None:
        s["sources"][0][key] = value

    return apply


@pytest.mark.parametrize(
    "damage",
    [
        drop_source,
        drop_first_source,
        duplicate_source,
        duplicate_reference,
        gap,
        swap_chunks,
        change("page_number", 9),
        change("chunk_index", 7),
        change("document_id", "other"),
        change("document_name", "renamed.pdf"),
        change("reference", 0),
        change("reference", "11"),
        change("reference", True),
        lambda s: s["sources"][0].pop("chunk_index"),
        lambda s: s.update(sources=[]),
        lambda s: s.update(sources=None),
        lambda s: s.pop("sections"),
        lambda s: s["sections"].pop("objective"),
        lambda s: s["sections"].update(objective=None),
        lambda s: s.update(document_id="missing"),
    ],
)
def test_bad_sources_or_summary_are_rejected(db: Path, damage) -> None:
    summary = make_summary(db, key_findings="Fine [12].")
    damage(summary)

    with pytest.raises(ValueError):
        prepare_report(summary, db_path=db)


def test_source_order_does_not_matter(db: Path) -> None:
    summary = make_summary(db, key_findings="Fine [12].")
    summary["sources"].reverse()

    [check] = prepare_report(summary, db_path=db)["checks"]

    assert check["cited_evidence"][0]["chunk_index"] == 1


@pytest.mark.parametrize(
    ("quote", "references", "within_cited"),
    [
        ("These people are paan vendors.", [12], True),
        ("These   people\nare paan vendors.", [12], True),
        # Shared text belongs to the cited passage, not its context.
        (SHARED_A, [12], True),
        ("begins the story.", [11], False),
        ("begins the story. shared words", [11, 12], False),
        ("two and three. Passage three", [12, 13], False),
        # Across the page break between context passages.
        ("ends page one. Passage four", [], False),
    ],
)
def test_quote_location(
    db: Path, quote: str, references: list[int], within_cited: bool
) -> None:
    check = only_check(db, "A claim [12].")

    match = find_quote(
        quote, check["cited_evidence"], check["context_evidence"]
    )

    assert match == {
        "found": bool(references),
        "references": references,
        "within_cited": within_cited,
    }


def test_quote_across_a_page_break(db: Path) -> None:
    check = only_check(db, "A claim [13][14].")

    match = find_quote(
        "ends page one. Passage four",
        check["cited_evidence"],
        check["context_evidence"],
    )

    assert match["references"] == [13, 14]
    assert match["within_cited"] is True


@pytest.mark.parametrize(
    "quote",
    [
        "",
        "These",  # Too short to mean anything.
        "These people are fruit vendors.",
        "these people are paan vendors.",
        "Another document entirely.",
        "Passage five is far away.",
    ],
)
def test_quote_not_found(db: Path, quote: str) -> None:
    check = only_check(db, "A claim [12].")

    match = find_quote(
        quote, check["cited_evidence"], check["context_evidence"]
    )

    assert match["found"] is False


def test_finding_a_quote_does_not_change_the_verdict(db: Path) -> None:
    check = only_check(db, "They sell fruit [12].")  # Contradicts the text.
    original = deepcopy(check)

    match = find_quote(
        "These people are paan vendors.",
        check["cited_evidence"],
        check["context_evidence"],
    )

    assert match["found"] is True
    assert check == original
    assert check["verdict"] is None


@pytest.mark.parametrize(
    ("stored", "quoted", "found"),
    [
        ("the ‘file was lost’ he said", "the 'file was lost' he said", True),
        ("the 'file was lost' he said", "the ‘file was lost’ he said", True),
        ("a “vendor cleaning” drive", 'a "vendor cleaning" drive', True),
        ("a “vendor cleaning” drive", "a 'vendor cleaning' drive", False),
        ("the ‘file was lost’ he said", "the file was lost he said", False),
    ],
)
def test_quote_mark_styles(
    tmp_path: Path, stored: str, quoted: str, found: bool
) -> None:
    db = tmp_path / "chroma"
    store(db, "paper", [(1, stored)])
    check = prepare_report(
        make_summary(db, key_findings="Claim [11]."), db_path=db
    )["checks"][0]

    match = find_quote(quoted, check["cited_evidence"], [])

    assert match["found"] is found
