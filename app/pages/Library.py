"""Streamlit page: upload PDFs and see what is indexed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app.library import index_upload, library_entries
from app.main import plain
from app.ui import page_header


def upload_section() -> None:
    """Take one PDF and index it when the button is pressed."""
    with st.container(border=True):
        st.markdown("**Add a research paper**")
        upload = st.file_uploader(
            "Choose a PDF file (up to 20 MB, with selectable text)",
            type=["pdf"],
        )
        if not st.button(
            "Index document", type="primary", disabled=upload is None
        ):
            return
        if upload is None:
            return

        try:
            with st.spinner("Reading and indexing..."):
                result = index_upload(upload.name, upload.getvalue())
        except (ValueError, OSError, RuntimeError) as error:
            st.error(f"Not indexed: {plain(str(error))}")
            return

        name = plain(result["document_name"])
        if result["status"] == "duplicate":
            st.info(
                f"This PDF is already in the library as {name}. "
                "Nothing was changed."
            )
            return
        st.success(
            f"Indexed {name}: {result['total_pages']} pages, "
            f"{result['chunk_count']} chunks."
        )
        if result["pages_without_text"]:
            pages = ", ".join(str(n) for n in result["pages_without_text"])
            st.warning(
                f"No text on page(s) {pages}. Scanned pages are not "
                "searchable."
            )


def library_section() -> None:
    """Show every indexed document."""
    st.subheader("Indexed papers")
    try:
        entries = library_entries()
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"The library could not be read: {plain(str(error))}")
        return
    if not entries:
        st.info(
            "No documents are indexed yet. Add a PDF above to start "
            "analyzing it."
        )
        return

    st.caption(
        f"{len(entries)} paper(s) available for Research Analysis and the "
        "Literature Review Matrix."
    )
    st.dataframe(
        [
            {
                "Name": entry["document_name"],
                "Status": "✓ Indexed",
                "Pages": str(entry["total_pages"] or "unknown"),
                "Pages with text": entry["pages_with_text"],
                "Chunks": entry["chunk_count"],
                "Document ID": entry["document_id"],
            }
            for entry in entries
        ],
        hide_index=True,
        column_config={"Name": st.column_config.TextColumn(width="large")},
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
