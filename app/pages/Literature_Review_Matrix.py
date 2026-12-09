"""Streamlit page: compare structured summaries of several papers.

An external AI service is called only when the button is pressed, and only for
papers with no saved summary. The results are kept in ``st.session_state``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from agent.synthesis import _is_not_stated
from app import matrix, matrix_view, questions
from app.main import plain
from app.messages import user_message
from app.ui import empty_state, page_header

COLUMN_NOTE = (
    "Each paper becomes one row with seven columns: "
    + ", ".join(matrix.COLUMNS.values())
    + ". Cells are written by an AI from the paper, cite their sources as "
    "[n] and are not verified. \u201cNot stated\u201d means the paper does "
    "not say; it is not a processing failure."
)


def restore_selection(labels: dict[str, str]) -> None:
    """Give the paper selector its last value after another page."""
    if "mx_papers" not in st.session_state:
        st.session_state["mx_papers"] = st.session_state.get(
            "saved_mx_papers", []
        )
    # A paper may have left the library since it was selected.
    st.session_state["mx_papers"] = [
        i for i in st.session_state["mx_papers"] if i in labels
    ]


def select_all(document_ids: list[str]) -> None:
    """Button callback: runs before the selector is drawn."""
    st.session_state["mx_papers"] = document_ids


def generate(selected: list[str], labels: dict[str, str]) -> None:
    """Summarize the selected papers one at a time, showing progress."""
    st.session_state.pop("matrix", None)
    st.session_state.pop("matrix_for", None)
    bar = st.progress(0.0)
    results = []
    for number, document_id in enumerate(selected):
        try:
            saved = matrix.cached_summary(document_id) is not None
        except (ValueError, OSError, RuntimeError):
            saved = False  # summarize_selected reports the real problem.
        action = "Reusing the saved summary of" if saved else "Summarizing"
        bar.progress(
            number / len(selected),
            text=plain(
                f"{action} paper {number + 1} of {len(selected)}: "
                f"{labels[document_id]}"
            ),
        )
        results.append(matrix.summarize_selected(document_id))
    bar.empty()
    st.session_state["matrix"] = results
    st.session_state["matrix_for"] = sorted(selected)


def show_outcome(results: list, labels: dict[str, str]) -> None:
    """Per-paper problems, then one line on how the run went."""
    for result in results:
        name = labels.get(result["document_id"], result["document_id"])
        if result["error"]:
            st.error(plain(f"{name}: {user_message(result['error'])}"))
        if result["warning"]:
            st.warning(plain(f"{name}: {result['warning']}"))
    found = matrix_view.counts(results)
    if found["failed"] and found["done"]:
        st.warning(
            f"{found['failed']} of {found['total']} paper(s) could not be "
            "summarized and are not in the matrix. The others are shown."
        )
    elif found["failed"]:
        st.warning(
            "No paper could be summarized, so there is no matrix. "
            "See the messages above."
        )


def paper_details(summary: dict) -> None:
    """One paper in full: every column, citation warnings and sources."""
    with st.expander(plain(summary["document_name"])):
        for key, heading in matrix.COLUMNS.items():
            st.markdown(f"**{heading}**")
            value = summary["sections"][key]
            if _is_not_stated(value):
                st.caption("Not stated in the paper.")
            else:
                st.text(value)  # Plain text: model output is untrusted.
        for warning in matrix.citation_warnings(summary):
            st.warning(plain(warning))
        sources = matrix.cited_sources(summary)
        if sources:
            st.markdown("**Sources cited**")
            st.dataframe(sources, hide_index=True)
        else:
            st.write("This summary cites no sources.")


def show_matrix(results: list, labels: dict[str, str]) -> None:
    """Show the table, the download and each paper's details."""
    show_outcome(results, labels)
    done = [r for r in results if r["summary"]]
    if not done:
        return
    summaries = [r["summary"] for r in done]
    found = matrix_view.counts(results)
    st.subheader("Matrix")
    st.caption(
        f"{found['done']} paper(s): {found['reused']} reused, "
        f"{found['new']} newly generated. Summaries are not verified. "
        "Reference numbers restart at 1 for each paper. Scroll sideways to "
        "see every column; long cells fold, so press Show more."
    )
    st.html(matrix_view.table_html([matrix.matrix_row(s) for s in summaries]))

    st.success(
        f"The matrix is ready to export: {found['done']} paper(s), with "
        "sources and citation warnings."
    )
    st.download_button(
        "Download CSV (includes sources)",
        data=matrix.to_csv(summaries),
        file_name="literature_review_matrix.csv",
        mime="text/csv",
    )
    st.caption(
        "Cells that begin with =, +, - or @ get a leading apostrophe, so a "
        "spreadsheet never runs them as formulas."
    )

    st.subheader("Paper details and sources")
    st.caption("Open a paper to read every column in full.")
    for summary in summaries:
        paper_details(summary)


def main() -> None:
    """Lay out the page."""
    page_header(
        "Literature Review Matrix",
        "Compare papers side by side. For each selected paper without a "
        "saved summary, the button sends the paper's whole text to an "
        "external AI service.",
    )

    try:
        labels = questions.paper_labels(questions.list_documents())
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"The library could not be read: {plain(str(error))}")
        return
    if not labels:
        empty_state(
            "No papers to compare yet",
            "Add a PDF on the Library page, then come back to build a "
            "matrix from your indexed papers.",
        )
        return

    restore_selection(labels)
    with st.container(border=True):
        st.subheader("Choose papers")
        selected = st.multiselect(
            "Papers", list(labels), format_func=labels.get, key="mx_papers",
            placeholder="Choose one or more indexed papers",
        )
        st.session_state["saved_mx_papers"] = selected
        count, everything = st.columns([3, 1], vertical_alignment="center")
        count.caption(f"{len(selected)} of {len(labels)} paper(s) selected.")
        everything.button(
            "Select all papers", type="tertiary", on_click=select_all,
            args=(list(labels),),
        )
        st.caption(COLUMN_NOTE)
        if selected:
            try:
                missing = sum(
                    matrix.cached_summary(i) is None for i in selected
                )
            except (ValueError, OSError, RuntimeError) as error:
                st.error(plain(user_message(str(error))))
                return
            st.write(
                f"Pressing the button will make {missing} external AI "
                f"request(s). {len(selected) - missing} paper(s) already "
                "have a saved summary and will be reused."
            )
        else:
            st.caption("Select at least one paper to generate a matrix.")
        pressed = st.button(
            "Generate matrix", type="primary", disabled=not selected
        )
    if pressed and selected:
        generate(selected, labels)

    results = st.session_state.get("matrix")
    if results is None:
        if not pressed:
            empty_state(
                "No matrix yet",
                "Choose papers above and press Generate matrix. Your "
                "matrix appears here and can be downloaded as CSV.",
            )
        return
    if st.session_state.get("matrix_for") != sorted(selected):
        st.warning(
            "The selected papers have changed since this matrix was made. "
            "Press Generate matrix to update it."
        )
    try:
        show_matrix(results, labels)
    except (KeyError, TypeError, IndexError):
        st.error(
            "This matrix is incomplete or damaged and cannot be shown. "
            "Press Generate matrix to build it again."
        )


if __name__ == "__main__":
    main()
