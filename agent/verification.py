"""Prepare a paper summary for evidence checking.

This is the deterministic part only: it splits sentences, gathers evidence,
validates sources and settles what code alone can decide. It calls no model,
so it never judges whether evidence supports a sentence.
"""

import re
from pathlib import Path
from typing import TypedDict

from agent.synthesis import (
    SECTIONS,
    PaperSummary,
    _check_citations,
    _is_not_stated,
    _remove_overlap,
)
from database.vector_store import DEFAULT_DB_PATH, get_document_chunks
from document_processing.chunker import Chunk

MIN_QUOTE_CHARACTERS = 15  # Shorter "quotes" match almost anything.
# What every verdict means. Calculations are never redone.
VERDICT_SCOPE = "source_support_only"
# Curly quote marks count as straight ones. One character for one.
STRAIGHT_QUOTES = str.maketrans(
    "‘’‚‛“”„‟", "''''\"\"\"\""
)

# A full stop after one of these does not end a sentence.
ABBREVIATIONS = (
    "i.e.", "e.g.", "no.", "nos.", "dr.", "mr.", "mrs.", "ms.", "prof.",
    "rs.", "vs.", "st.", "fig.", "approx.", "al.", "p.", "pp.", "vol.",
)

# Sentence end, any closing quotes and trailing citations, then a new start.
BOUNDARY = re.compile(
    r"([.!?][\"'’”)]*(?:\s*\[[^\[\]]*\])*)"
    r"\s+(?=[A-Z0-9\"'‘“(])"
)


class Evidence(TypedDict):
    """One passage, with text it shares with a neighbour counted only once."""

    reference: int
    document_id: str
    page_number: int
    chunk_index: int
    text: str


class SentenceCheck(TypedDict):
    """One summary sentence and what is known about it so far."""

    section: str
    sentence: str  # Exactly as in the summary.
    previous_sentence: str  # For reading pronouns; it is not evidence.
    references: list[int]
    invalid_references: list[str]
    verdict: str | None  # None until something has judged it.
    explanation: str
    checked_by: str  # "code" or "not_checked" at this stage.
    quote: str
    quote_verified: bool  # Says nothing about whether the verdict is right.
    needs_review: bool
    cited_evidence: list[Evidence]
    context_evidence: list[Evidence]  # Surrounding text that was not cited.


class EvidenceReport(TypedDict):
    """Check results, kept apart from the summary itself."""

    document_id: str
    document_name: str
    checks: list[SentenceCheck]
    not_stated_sections: list[str]  # Absence is not verified.
    complete: bool  # False while any sentence is unchecked.
    verdict_scope: str  # A verdict says nothing about correct arithmetic.
    errors: list[str]  # Why any sentence could not be checked.


class QuoteMatch(TypedDict):
    """Where a quote appears. This is not a judgement of support."""

    found: bool
    references: list[int]
    within_cited: bool


def prepare_report(
    summary: PaperSummary,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> EvidenceReport:
    """Split a summary into sentences and attach each one's evidence.

    A sentence without a valid citation is marked ``needs_context`` by code.
    Every other sentence is left unchecked, with no verdict. The summary is
    not changed.

    Args:
        summary: The result of ``summarize_document``.
        db_path: Folder that holds the database.

    Returns:
        A report with one check per sentence.

    Raises:
        ValueError: The summary is malformed, or its sources do not match the
            stored chunks.
    """
    chunks, chunks_by_reference = _validate_sources(summary, db_path)

    # Match summarize_document: a chunk it did not send cannot be cited.
    citable = {
        reference
        for reference, text in zip(chunks_by_reference, _remove_overlap(chunks))
        if text.strip()
    }

    checks: list[SentenceCheck] = []
    not_stated: list[str] = []

    for section in SECTIONS:
        text = summary["sections"][section]
        if _is_not_stated(text):
            not_stated.append(section)
            continue

        previous = ""
        for sentence in split_sentences(text):
            references, invalid = _sentence_citations(sentence, citable)
            cited, context = _gather_evidence(references, chunks_by_reference)
            checks.append(
                {
                    "section": section,
                    "sentence": sentence,
                    "previous_sentence": previous,
                    "references": references,
                    "invalid_references": invalid,
                    "verdict": None if references else "needs_context",
                    "explanation": (
                        "Not yet checked against its evidence."
                        if references
                        else "The sentence has no valid citation."
                    ),
                    "checked_by": "not_checked" if references else "code",
                    "quote": "",
                    "quote_verified": False,
                    # Nothing is assumed to be supported.
                    "needs_review": True,
                    "cited_evidence": cited,
                    "context_evidence": context,
                }
            )
            previous = sentence

    return {
        "document_id": summary["document_id"],
        "document_name": summary["document_name"],
        "checks": checks,
        "not_stated_sections": not_stated,
        "complete": all(c["checked_by"] != "not_checked" for c in checks),
        "verdict_scope": VERDICT_SCOPE,
        "errors": [],
    }


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping each one's citations with it."""
    sentences: list[str] = []

    for line in text.splitlines():
        start = 0
        for match in BOUNDARY.finditer(line):
            end = match.end(1)
            if _is_abbreviation(line[: match.start(1) + 1]):
                continue
            sentences.append(line[start:end].strip())
            start = match.end()
        sentences.append(line[start:].strip())

    return [sentence for sentence in sentences if sentence]


def find_quote(
    quote: str,
    cited: list[Evidence],
    context: list[Evidence],
) -> QuoteMatch:
    """Look for an exact quote in a sentence's evidence.

    Differences in spacing, line breaks and curly versus straight quote marks
    are ignored; nothing else is. A
    quote may run across neighbouring passages. Finding it does not show that
    it supports anything.

    Returns:
        Whether it was found, the references it touches, and whether it lies
        entirely in cited passages. Quotes shorter than
        ``MIN_QUOTE_CHARACTERS`` are never accepted.
    """
    wanted = " ".join(quote.translate(STRAIGHT_QUOTES).split())
    result: QuoteMatch = {
        "found": False,
        "references": [],
        "within_cited": False,
    }
    if len(wanted) < MIN_QUOTE_CHARACTERS:
        return result

    cited_references = {item["reference"] for item in cited}
    for run in _continuous_runs(cited + context):
        text, owners = _join_run(run)
        text = text.translate(STRAIGHT_QUOTES)
        start = text.find(wanted)
        while start != -1:
            touched = sorted(
                {r for r in owners[start : start + len(wanted)] if r}
            )
            within = set(touched) <= cited_references
            # Prefer a match that lies wholly in cited text.
            if not result["found"] or within:
                result = {
                    "found": True,
                    "references": touched,
                    "within_cited": within,
                }
            if within:
                return result
            start = text.find(wanted, start + 1)

    return result


def _validate_sources(
    summary: PaperSummary, db_path: str | Path
) -> tuple[list[Chunk], dict[int, Chunk]]:
    """Check that every source points to exactly one stored chunk.

    Returns the document's chunks, and the same chunks keyed by reference.
    """
    try:
        document_id = summary["document_id"]
        name = summary["document_name"]
        sections = summary["sections"]
        sources = summary["sources"]
        if set(sections) != set(SECTIONS) or not all(
            isinstance(value, str) for value in sections.values()
        ):
            raise ValueError("The summary's sections are not as expected.")
        for source in sources:
            for key in ("reference", "page_number", "chunk_index"):
                if type(source[key]) is not int:
                    raise ValueError(f"A source's {key} is not an integer.")
            if source["reference"] < 1:
                raise ValueError("A source reference is below 1.")
            if source["document_id"] != document_id:
                raise ValueError("A source belongs to a different document.")
            if source["document_name"] != name:
                raise ValueError("A source has a different document name.")
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"The summary is missing or has a malformed field: {error}"
        ) from None

    references = sorted(source["reference"] for source in sources)
    if len(set(references)) != len(references):
        raise ValueError("A source reference is listed more than once.")
    if references and references != list(
        range(references[0], references[0] + len(references))
    ):
        raise ValueError("Source references have gaps.")

    chunks = get_document_chunks(document_id, db_path=db_path)
    if not chunks:
        raise ValueError("The summarized document is not in the database.")
    if len(sources) != len(chunks):
        raise ValueError(
            f"The summary has {len(sources)} sources, but the document has "
            f"{len(chunks)} stored chunks."
        )

    chunks_by_reference: dict[int, Chunk] = {}
    ordered = sorted(sources, key=lambda source: source["reference"])
    for source, chunk in zip(ordered, chunks, strict=True):
        for key in ("chunk_index", "page_number", "document_name"):
            if source[key] != chunk[key]:
                raise ValueError(
                    f"Source [{source['reference']}] does not match the "
                    f"stored chunk's {key}."
                )
        chunks_by_reference[source["reference"]] = chunk

    return chunks, chunks_by_reference


def _is_abbreviation(text_to_full_stop: str) -> bool:
    """Whether the final full stop belongs to an abbreviation or initial."""
    if not text_to_full_stop.endswith("."):
        return False
    word = text_to_full_stop.split()[-1].lstrip("([\"'‘“")
    # A single capital letter, alone or after another initial, as in "M.S."
    initial = re.fullmatch(r"(?:[A-Z]\.)+", word)
    return bool(initial) or word.lower() in ABBREVIATIONS


def _sentence_citations(
    sentence: str, citable: set[int]
) -> tuple[list[int], list[str]]:
    """Return a sentence's valid reference numbers and its invalid citations."""
    _, invalid = _check_citations(sentence, citable)
    references: set[int] = set()

    for group in re.findall(r"\[([^\[\]]*)\]", sentence):
        for item in (part.strip() for part in group.split(",")):
            # Reuse the summary's own rule for what counts as valid.
            if _check_citations(f"[{item}]", citable)[0]:
                bounds = [int(number) for number in re.findall(r"\d+", item)]
                references.update(range(bounds[0], bounds[-1] + 1))

    return sorted(references), list(dict.fromkeys(invalid))


def _gather_evidence(
    references: list[int], chunks_by_reference: dict[int, Chunk]
) -> tuple[list[Evidence], list[Evidence]]:
    """Return cited passages, and the uncited ones just before and after.

    All chunks come from one document, so context cannot cross documents.
    Where neighbouring passages repeat text, a cited passage keeps it and the
    context passage loses it. Between two of the same kind, the first keeps it.
    """
    cited = set(references)
    wanted = {
        neighbour
        for reference in cited
        for neighbour in (reference - 1, reference, reference + 1)
        if neighbour in chunks_by_reference
    }
    texts = {r: chunks_by_reference[r]["text"] for r in wanted}

    for second in sorted(wanted):
        first = second - 1
        if first not in wanted:
            continue
        original = chunks_by_reference[second]["text"]
        trimmed = _remove_overlap(
            [chunks_by_reference[first], chunks_by_reference[second]]
        )[1]
        size = len(original) - len(trimmed)
        if not size:
            continue
        if second in cited and first not in cited:
            texts[first] = texts[first][:-size]
        else:
            texts[second] = texts[second][size:]

    def evidence(reference: int) -> Evidence:
        chunk = chunks_by_reference[reference]
        return {
            "reference": reference,
            "document_id": chunk["document_id"],
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "text": texts[reference],
        }

    return (
        [evidence(r) for r in sorted(cited)],
        [evidence(r) for r in sorted(wanted - cited) if texts[r].strip()],
    )


def _continuous_runs(evidence: list[Evidence]) -> list[list[Evidence]]:
    """Group passages that follow one another in the document."""
    runs: list[list[Evidence]] = []
    for item in sorted(evidence, key=lambda e: e["chunk_index"]):
        if runs and runs[-1][-1]["chunk_index"] + 1 == item["chunk_index"]:
            runs[-1].append(item)
        else:
            runs.append([item])
    return runs


def _join_run(run: list[Evidence]) -> tuple[str, list[int | None]]:
    """Join passages, normalising spacing and noting each character's source.

    Passages that shared text were cut exactly at the join, so no space is
    added there unless one was in the text. A page break counts as a space.
    """
    text: list[str] = []
    owners: list[int | None] = []
    previous_page: int | None = None

    for item in run:
        piece = item["text"]
        if previous_page is not None and item["page_number"] != previous_page:
            piece = " " + piece
        previous_page = item["page_number"]

        for character in piece:
            if character.isspace():
                if text and text[-1] != " ":
                    text.append(" ")
                    owners.append(None)  # Spacing belongs to no passage.
            else:
                text.append(character)
                owners.append(item["reference"])

    return "".join(text), owners
