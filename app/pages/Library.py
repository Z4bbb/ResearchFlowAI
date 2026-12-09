"""Streamlit page: upload PDFs and see what is indexed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import library_view
from app.library import library_entries
from app.main import plain
from app.ui import empty_state, page_header

RESULT_KEY = "lib_result"  # Last finished upload, kept across reruns.
UPLOADER_KEY = "lib_uploader_n"  # Changing the key clears the file chooser.


def show_result(outcome: library_view.Outcome | None) -> None:
    """Describe the last finished upload."""
    if outcome is None or outcome["result"] is None:
        return
    result = outcome["result"]
    name = plain(result["document_name"])
    if outcome["kind"] == "duplicate":
        st.info(
            f"**Already in the library:** {name}. This exact file is "
            "indexed, so nothing was changed."
        )
        return
    st.success(
        f"**Indexed {name}.** {result['total_pages']} pages, "
        f"{result['chunk_count']} chunks. It is ready for Research Analysis "
        "and the Literature Review Matrix."
    )
    if result["pages_without_text"]:
        pages = ", ".join(str(n) for n in result["pages_without_text"])
        st.warning(
            f"No text on page(s) {pages}. Scanned pages are not searchable."
        )


def upload_section() -> None:
    """Take one PDF and index it when the button is pressed."""
    counter = st.session_state.setdefault(UPLOADER_KEY, 0)
    with st.container(border=True):
        st.subheader("Add a research paper")
        st.caption(
            f"PDF files only, up to {library_view.MAX_MB} MB, with "
            "selectable text. Scanned pages cannot be searched."
        )
        upload = st.file_uploader(
            "PDF file to add", type=["pdf"], key=f"lib_upload_{counter}",
            label_visibility="collapsed",
        )
        problem = None
        if upload is not None:
            problem = library_view.selection_problem(upload.name, upload.size)
            st.markdown(
                f"**{plain(upload.name)}** · "
                f"{library_view.format_size(upload.size)}"
            )
            if problem:
                st.error(f"Cannot index this file: {problem}")
        clicked = st.button(
            "Index document", type="primary",
            disabled=upload is None or problem is not None,
        )
        if not clicked or upload is None or problem:
            show_result(st.session_state.get(RESULT_KEY))
            return

        st.session_state.pop(RESULT_KEY, None)
        with st.status(
            "Reading, splitting and indexing the paper. The first upload "
            "can take longer while the search model loads.",
        ) as status:
            outcome = library_view.submit(upload.name, upload.getvalue())
            if outcome["kind"] == "error":
                status.update(label="Not indexed", state="error")
            else:
                status.update(label="Finished", state="complete")
        if outcome["kind"] == "error":
            st.error(f"**Not indexed.** {plain(outcome['message'])}")
            return
        # Keep the result, then clear the chooser so the file cannot be
        # submitted twice by accident.
        st.session_state[RESULT_KEY] = outcome
        st.session_state[UPLOADER_KEY] = counter + 1
        st.rerun()


def library_section() -> None:
    """Show every indexed document."""
    st.subheader("Indexed papers")
    try:
        entries = library_entries()
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"The library could not be read: {plain(str(error))}")
        return
    if not entries:
        empty_state(
            "Your library is empty",
            "Add a PDF above to get started. Once it is indexed you can ask "
            "questions about it in Research Analysis and compare it with "
            "other papers.",
        )
        return

    papers, chunks = library_view.totals(entries)
    first, second, _ = st.columns([1, 1, 2])
    first.metric("Papers", papers)
    second.metric("Searchable chunks", chunks)

    query = ""
    if papers >= library_view.FILTER_THRESHOLD:
        query = st.text_input("Filter by name", placeholder="Type to filter")
    rows = library_view.table_rows(entries, query)
    if not rows:
        st.info("No paper matches that filter.")
        return
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Name": st.column_config.TextColumn(width="large"),
            "Status": st.column_config.TextColumn(width="medium"),
            "ID": st.column_config.TextColumn(
                help="First 8 characters of the document ID."
            ),
        },
    )
    st.caption(
        "Total pages is known only for PDFs uploaded through this page."
    )


def main() -> None:
    """Lay out the page."""
    page_header(
        "Library",
        "Upload and index research papers. PDFs are processed and stored on "
        "this computer. Indexing sends nothing to external services.",
    )
    upload_section()
    # Drawn after the upload, so a new document appears straight away.
    library_section()


if __name__ == "__main__":
    main()
