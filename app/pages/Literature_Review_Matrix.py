"""Streamlit page: compare structured summaries of several papers.

DeepSeek is called only when the button is pressed, and only for papers with
no saved summary. The results are kept in ``st.session_state``.
"""

import re
import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from agent.synthesis import NOT_STATED
from app import matrix, questions
from app.main import plain


# st.table centres text vertically, which hides it beside a long cell.
TABLE_STYLE = """<style>
.matrix-scroll { overflow: auto; max-height: 70vh; border: 1px solid #d5dee4;
  border-radius: 8px; }
.matrix { border-collapse: separate; border-spacing: 0; min-width: 1500px;
  font-size: 0.9rem; line-height: 1.5; color: #16242f; }
.matrix th, .matrix td {
  border-right: 1px solid #d5dee4; border-bottom: 1px solid #d5dee4;
  padding: 10px 12px; vertical-align: top; text-align: left;
  white-space: pre-wrap; min-width: 200px; overflow-wrap: anywhere;
}
.matrix th { position: sticky; top: 0; background: #f2f5f7; z-index: 1; }
.matrix td:first-child { position: sticky; left: 0; background: #fff;
  font-weight: 600; min-width: 160px; max-width: 220px; }
.matrix th:first-child { left: 0; z-index: 2; }
.matrix td.missing { color: #5d6b76; font-style: italic;
  background: #fafbfc; }
.matrix .cite { color: #12586e; font-weight: 600; }
</style>"""


def cell(value: str) -> str:
    """One cell: escaped first, then citations and gaps are marked."""
    if value == NOT_STATED:
        return f'<td class="missing">— {escape(value)}</td>'
    marked = re.sub(
        r"\[\d+(?:\s*,\s*\d+)*\]",
        r'<span class="cite">\g<0></span>',
        escape(value),
    )
    return f"<td>{marked}</td>"


def table_html(rows: list[dict[str, str]]) -> str:
    """Build the table. Every value is escaped: the text is untrusted."""
    head = "".join(f"<th>{escape(name)}</th>" for name in rows[0])
    body = "".join(
        "<tr>"
        + "".join(cell(value) for value in row.values())
        + "</tr>"
        for row in rows
    )
    return (
        f'{TABLE_STYLE}<div class="matrix-scroll"><table class="matrix">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def generate(selected: list[str], labels: dict[str, str]) -> None:
    """Summarize the selected papers one at a time, showing progress."""
    st.session_state.pop("matrix", None)
    bar = st.progress(0.0)
    results = []
    for number, document_id in enumerate(selected):
        bar.progress(
            number / len(selected),
            text=plain(
                f"Paper {number + 1} of {len(selected)}: {labels[document_id]}"
            ),
        )
        results.append(matrix.summarize_selected(document_id))
    bar.empty()
    st.session_state["matrix"] = results


def show_matrix(results: list, labels: dict[str, str]) -> None:
    """Show the table, each paper's sources and the download."""
    for result in results:
        name = labels.get(result["document_id"], result["document_id"])
        if result["error"]:
            st.error(plain(f"{name}: {result['error']}"))
        if result["warning"]:
            st.warning(plain(f"{name}: {result['warning']}"))

    done = [r for r in results if r["summary"]]
    if not done:
        return
    summaries = [r["summary"] for r in done]
    reused = sum(r["from_cache"] for r in done)
    st.subheader("Matrix")
    st.caption(
        f"{len(done)} paper(s): {reused} reused, {len(done) - reused} newly "
        "generated. Summaries are not verified. Reference numbers restart at "
        "1 for each paper."
    )
    st.html(table_html([matrix.matrix_row(s) for s in summaries]))
    st.download_button(
        "Download CSV (includes sources)",
        data=matrix.to_csv(summaries),
        file_name="literature_review_matrix.csv",
        mime="text/csv",
    )

    st.subheader("Sources and citation warnings")
    for summary in summaries:
        with st.expander(plain(summary["document_name"])):
            for warning in matrix.citation_warnings(summary):
                st.warning(plain(warning))
            sources = matrix.cited_sources(summary)
            if sources:
                st.dataframe(sources, hide_index=True)
            else:
                st.write("This summary cites no sources.")


def main() -> None:
    """Lay out the page."""
    st.set_page_config(
        page_title="Literature Review Matrix - ResearchFlow AI", layout="wide"
    )
    st.title("Literature Review Matrix")
    st.caption(
        "For each selected paper without a saved summary, the button sends "
        "the paper's whole text to DeepSeek."
    )

    try:
        labels = questions.paper_labels(questions.list_documents())
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"The library could not be read: {plain(str(error))}")
        return
    if not labels:
        st.info("No papers are indexed yet. Add a PDF on the Library page.")
        return

    selected = st.multiselect("Papers", list(labels), format_func=labels.get)
    if selected:
        try:
            missing = sum(matrix.cached_summary(i) is None for i in selected)
        except (ValueError, OSError, RuntimeError) as error:
            st.error(plain(str(error)))
            return
        st.write(f"Pressing the button will make {missing} DeepSeek request(s).")

    if st.button("Generate matrix", type="primary"):
        if not selected:
            st.error("Select at least one paper.")
        else:
            generate(selected, labels)

    if "matrix" in st.session_state:
        show_matrix(st.session_state["matrix"], labels)


if __name__ == "__main__":
    main()
