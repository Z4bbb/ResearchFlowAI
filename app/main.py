"""ResearchFlow AI's application shell: branding, styling and navigation.

Run from the project folder:
    .\\.venv\\Scripts\\python.exe -m streamlit run app/main.py

Streamlit runs this file again after every interaction, then the chosen page.
"""

import re
import sys
from pathlib import Path

# Streamlit puts app/ on the import path, not the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
LOGO = ASSETS / "logo.svg"
LOGO_MARK = ASSETS / "logo_mark.svg"
STYLESHEET = Path(__file__).resolve().parent / "styles.css"

SIDEBAR_TITLE = "Data & Privacy"
SIDEBAR_NOTE = (
    "Your research documents are stored locally. Some analysis features use "
    "external services to process submitted content."
)


def stylesheet() -> str:
    """The design system CSS, wrapped for ``st.html``. Fixed file content."""
    return f"<style>{STYLESHEET.read_text(encoding='utf-8')}</style>"


def plain(text: str) -> str:
    """Escape Markdown, because filenames and errors are untrusted."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", text)


def main() -> None:
    """Draw the shell and run the chosen page."""
    st.set_page_config(
        page_title="ResearchFlow AI", page_icon=str(LOGO_MARK), layout="wide"
    )
    st.logo(str(LOGO), icon_image=str(LOGO_MARK), size="large")
    st.html(stylesheet())
    page = st.navigation(
        [
            st.Page(
                "pages/Library.py", title="Library",
                icon=":material/library_books:", default=True,
            ),
            st.Page(
                "pages/Research_Analysis.py", title="Research Analysis",
                icon=":material/query_stats:",
            ),
            st.Page(
                "pages/Literature_Review_Matrix.py",
                title="Literature Review Matrix",
                icon=":material/table_chart:",
            ),
            st.Page(
                "pages/Reports.py", title="Reports",
                icon=":material/description:",
            ),
        ]
    )
    st.sidebar.markdown(
        f'<p class="rf-sidebar-note"><strong>{SIDEBAR_TITLE.replace("&", "&amp;")}'
        f"</strong><br>{SIDEBAR_NOTE}</p>",
        unsafe_allow_html=True,
    )
    page.run()


if __name__ == "__main__":
    main()
