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

LOGO = Path(__file__).resolve().parent / "assets" / "logo.svg"

# Colours, fonts and corners are set in .streamlit/config.toml. This holds only
# what the theme cannot express. It is fixed text: nothing is put into it.
STYLE = """<style>
.stMainBlockContainer { max-width: 1120px; padding-top: 3.5rem; }
.stMainBlockContainer h1 { letter-spacing: -0.02em; padding-bottom: 0.25rem; }
.stMainBlockContainer h3 { padding-top: 1.25rem; }
[data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere;
  font-family: inherit; line-height: 1.65; }
</style>"""


def plain(text: str) -> str:
    """Escape Markdown, because filenames and errors are untrusted."""
    return re.sub(r"([\\`*_{}\[\]<>()#+\-.!|~$:])", r"\\\1", text)


def main() -> None:
    """Draw the shell and run the chosen page."""
    st.set_page_config(page_title="ResearchFlow AI", layout="wide")
    st.logo(str(LOGO), size="large")
    st.html(STYLE)
    page = st.navigation(
        [
            st.Page("pages/Library.py", title="Library", default=True),
            st.Page("pages/Research_Analysis.py", title="Research Analysis"),
            st.Page(
                "pages/Literature_Review_Matrix.py",
                title="Literature Review Matrix",
            ),
            st.Page("pages/Reports.py", title="Reports"),
        ]
    )
    page.run()


if __name__ == "__main__":
    main()
