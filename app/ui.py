"""Shared interface pieces used by every page."""

import streamlit as st


def page_header(title: str, description: str) -> None:
    """Draw the page title and its one-sentence description.

    Styling comes from ``app/styles.css``. The description is fixed text
    written by the pages, never user or model content.
    """
    st.title(title)
    st.caption(description)
