"""Display logic for the Literature Review Matrix page. No Streamlit code.

Builds the HTML table and the result counts. Every value in the table comes
from a paper summary, which is untrusted model output, so each one is escaped
before any markup is added. Styling lives in ``app/styles.css``.
"""

import re
from html import escape

from agent.synthesis import NOT_STATED

LONG_CELL = 280  # Characters shown before "Show more" appears.
CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def split_preview(text: str, limit: int = LONG_CELL) -> tuple[str, str]:
    """Split long text at a space, never inside a ``[1, 2]`` citation.

    Returns ``(text, "")`` when it is short enough or has no good break.
    """
    if len(text) <= limit:
        return text, ""
    for index in range(limit, 0, -1):
        if text[index].isspace() and (
            text[:index].count("[") == text[:index].count("]")
        ):
            return text[:index].rstrip(), text[index:].lstrip()
    return text, ""


def mark_citations(escaped: str) -> str:
    """Highlight citation numbers in text that is already escaped."""
    return CITATION.sub(r'<span class="cite">\g<0></span>', escaped)


def cell(value: str) -> str:
    """One table cell. A missing value is marked, a long one is foldable."""
    if value == NOT_STATED:
        return f'<td class="missing">— {escape(value)}</td>'
    head, rest = split_preview(value)
    if not rest:
        return f"<td>{mark_citations(escape(value))}</td>"
    return (
        f"<td>{mark_citations(escape(head))} "
        f"<details><summary>Show more</summary>"
        f"{mark_citations(escape(rest))}</details></td>"
    )


def table_html(rows: list[dict[str, str]]) -> str:
    """The matrix as a scrollable table, one row per paper."""
    head = "".join(
        f'<th scope="col">{escape(name)}</th>' for name in rows[0]
    )
    body = "".join(
        "<tr>" + "".join(cell(value) for value in row.values()) + "</tr>"
        for row in rows
    )
    return (
        '<div class="matrix-scroll" tabindex="0" role="region" '
        'aria-label="Literature review matrix">'
        '<table class="matrix"><caption class="sr-only">Literature review '
        "matrix with one row per paper</caption>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def counts(results: list[dict]) -> dict[str, int]:
    """How many papers were summarized, reused, newly made or failed."""
    done = [r for r in results if r["summary"]]
    reused = sum(bool(r["from_cache"]) for r in done)
    return {
        "total": len(results),
        "done": len(done),
        "reused": reused,
        "new": len(done) - reused,
        "failed": len(results) - len(done),
    }
