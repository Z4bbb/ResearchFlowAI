"""Shared interface pieces used by every page."""

import streamlit as st


def page_header(title: str, description: str) -> None:
    """Draw the page title and its one-sentence description.

    Styling comes from ``app/styles.css``. The description is fixed text
    written by the pages, never user or model content.
    """
    st.title(title)
    st.caption(description)


def empty_state(title: str, body: str) -> None:
    """A bordered note for a page with nothing to show yet.

    Say what is missing and how to proceed. Fixed text only.
    """
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.write(body)
