# ResearchFlow AI

A research assistant for your own PDFs: ask questions with cited answers, compare papers, and build a literature review matrix.

## Features

| Page | What it does |
|---|---|
| Library | Upload PDFs (up to 20 MB) and index them |
| Research Analysis | Ask a question across selected papers and get a cited answer, key findings, relationships between papers, research gaps and sources |
| Literature Review Matrix | One row per paper, seven columns, with citations |
| Reports | Reopen comparisons saved on your computer |

AI-written results are not verified. Check them against the cited passages.

## How it works

1. PyMuPDF extracts text page by page.
2. The text is split into chunks that keep their document and page number.
3. Sentence Transformers embeds the chunks, and ChromaDB stores them.
4. For a question, the closest passages are retrieved and sent to DeepSeek, which writes an answer that cites them.

Web search, a LangGraph agent and Python data analysis are planned, not built.

## Status

It is a single-user local tool and is **not ready for public deployment**. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Stack

Python 3.13, Streamlit, PyMuPDF, Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB, DeepSeek API, Plotly.

## Setup (Windows)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # then add your DeepSeek key
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

On macOS or Linux, use `.venv/bin/python`. The embedding model is downloaded the first time it is needed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Privacy

PDFs, the vector index and saved results stay on your computer. Questions, retrieved passages and, for summaries and comparisons, paper text are sent to DeepSeek.

## Layout

| Path | Holds |
|---|---|
| `app/` | Streamlit pages and interface logic |
| `agent/` | Answering, synthesis and evidence checks |
| `document_processing/` | PDF loading, chunking, embedding |
| `database/` | ChromaDB storage |
| `scripts/` | Manual evaluation tools (some send data with `--send`) |
| `tests/` | pytest suite |
