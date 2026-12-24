# ResearchFlow AI

**An AI research assistant that shows its evidence.** Upload research papers as PDFs, ask a question, and get an answer that cites the paper and page. With two or more papers, it also compares them: shared themes, agreements, differences, conflicts and research gaps.

It runs on one computer, for one person. Papers are read, indexed and stored locally. The text needed for an answer or a comparison is sent to the DeepSeek API.

![The relationship map: two papers linked by shared themes, agreements, differences and suggested research directions](docs/images/relationship-map.png)

## The problem

Comparing papers by hand is slow, and a chatbot that summarizes them can invent a finding or a citation. ResearchFlow does the reading and sorting, but keeps every statement tied to a numbered passage, so a person can open the source and check it.

## How it works

```mermaid
flowchart TD
    pdf["Upload a PDF"] --> check{"Valid PDF<br/>and new?"}
    check -->|no| stop["Rejected, or already<br/>in the library"]
    check -->|yes| text["Extract text page by page<br/>PyMuPDF"]
    text --> chunk["Split into chunks<br/>each keeps its page number"]
    chunk --> embed["Embed on this computer<br/>Sentence Transformers"]
    embed --> db[("ChromaDB")]

    q["Ask a question"] --> find["Find the closest passages<br/>in each selected paper"]
    db --> find
    find --> answer["Write a cited answer<br/>DeepSeek"]
    answer --> cites["Check that every citation<br/>matches a passage"]
    cites --> view["Answer, findings, relationships,<br/>gaps and sources"]

    db --> sum["Summarize each paper<br/>DeepSeek, saved and reused"]
    sum --> compare["Compare the papers<br/>DeepSeek"]
    compare --> rules{"Passes the<br/>code checks?"}
    rules -->|yes| view
    rules -->|no| reject["Set aside,<br/>with the reason"]

    classDef aiStep fill:#fbe122,stroke:#12586e,color:#16242f
    classDef rules fill:#12586e,stroke:#16242f,color:#ffffff
    class answer,sum,compare aiStep
    class check,cites,rules rules
```

Yellow steps send text to DeepSeek. Dark steps are fixed rules in code. Everything else runs locally.

**The ideas behind it**

- **Page numbers are never lost.** Papers are split one page at a time, so every passage knows its document and page.
- **The AI writes, code checks.** A citation that matches no passage is flagged. A theme or agreement needs statements from at least two papers, and an author-stated gap needs a quotation from the paper. Items that fail are kept apart, with the reason.
- **No paper is crowded out.** Each selected paper is searched separately, so a long paper cannot hide a short one.
- **"Not comparable" is a valid result.** The app can say that papers do not address the same question instead of forcing an agreement.
- **Suggestions are labeled.** Gaps stated by the authors and directions suggested by the model are shown separately.
- **Paid work is reused.** Summaries and comparisons are saved, and the page shows how many AI requests a button may make before you press it.

## Screens

| | |
|---|---|
| ![The library: an upload box and a table of indexed papers](docs/images/library.png) | ![Key findings for each paper, with reference numbers](docs/images/key-findings.png) |
| **Library.** Add PDFs and see what is indexed | **Key findings.** Each one has reference numbers and is marked for review |
| ![Research gaps: author-stated gaps and suggestions from the model, kept apart](docs/images/research-gaps.png) | ![Sources: the passages behind a finding, with file name and page](docs/images/sources.png) |
| **Research gaps.** What the authors said and what the model suggests | **Sources.** The passages behind each statement, by page |
| ![The literature review matrix: one row per paper](docs/images/literature-matrix.png) | ![A saved comparison on the Reports page](docs/images/reports.png) |
| **Literature review matrix.** One row per paper, with CSV export | **Reports.** Saved comparisons, with JSON export |

The pictures show real, unedited model output about published papers. It has not been fact-checked. The papers themselves are not in this repository.

## What was tested

| | Result |
|---|---|
| Automated tests, with stand-ins for DeepSeek | 725 passed on 2026-12-25 |
| Evidence checker on one AI-written summary with labeled sentences, six runs with real DeepSeek answers | Accepted all 11 correct sentences in every run, but caught **at most 1 of 3 known errors** |

**The evidence checker is an aid, not a guarantee.** It asks the same kind of AI whether a passage supports a finding, and it missed most of the known errors. The test is also small: one paper, and labels not yet confirmed by a person. The app therefore marks its verdicts for review. Read the cited passage before relying on a finding.

## Try it

You need Python 3.13 and, for the AI features, your own [DeepSeek](https://platform.deepseek.com) API key. In PowerShell:

```powershell
git clone https://github.com/Z4bbb/ResearchFlowAI.git
Set-Location ResearchFlowAI
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Put your key in `.env` as `DEEPSEEK_API_KEY`, then start the app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open <http://localhost:8501>, add a PDF on the **Library** page, then ask a question on **Research Analysis**.

- Uploading and indexing work without a key. Answers, comparisons and new summaries need one, and DeepSeek charges for them.
- The first upload downloads the embedding model, so it needs internet access and takes longer.

To run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Limits

- PDFs up to 20 MB with selectable text. Scanned pages are not read.
- Up to 100,000 characters per paper, and for all papers in one comparison together.
- One user, one computer. There is no login, so it is **not ready to be put on the internet**. [Deployment readiness](docs/DEPLOYMENT.md) lists what is missing.
- There is no button to delete a paper or a report yet.

**Planned, not built:** web search, an agent that chooses its own tools, Python data analysis and full written reports.

## Built with

| Part | Tool |
|---|---|
| Interface | Streamlit, Plotly |
| PDF text | PyMuPDF |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`), run locally |
| Vector storage | ChromaDB |
| Answers, summaries and comparisons | DeepSeek, through the OpenAI Python client |
| Tests | pytest |

It was built one feature at a time with Claude Code as a coding assistant, as a project to learn how retrieval-augmented generation (RAG) works.

## Project structure

| Folder | What it does |
|---|---|
| [`app/`](app) | The Streamlit pages and the logic behind them |
| [`agent/`](agent) | Answers, summaries, comparisons and evidence checks |
| [`document_processing/`](document_processing) | PDF text, chunks and embeddings |
| [`database/`](database) | Storing and searching passages in ChromaDB |
| [`scripts/`](scripts) | Command-line tools for trying and evaluating the pipeline |
| [`tests/`](tests) | Automated tests |
| [`docs/`](docs) | [Deployment readiness](docs/DEPLOYMENT.md) and the pictures above |

## Privacy and security

- **What leaves your computer:** an answer sends your question and the matching passages. A comparison or a new summary sends the full text of the selected papers. An evidence check sends findings with their passages. All of it goes to DeepSeek, so do not use confidential papers unless its terms allow it.
- **What stays:** your PDFs, the search index and saved results are in local folders that Git ignores.
- The API key is read from `.env`, which Git also ignores.
- Text from papers is treated as data, never as instructions, and uploaded files are checked before they are saved.
