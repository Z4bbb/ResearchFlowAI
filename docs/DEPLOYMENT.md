# ResearchFlow AI: deployment readiness

Status: **not ready for public deployment.** The app is a solid single-user
local tool. Putting it on the internet as it is would expose every user's
documents to every other visitor and let anyone spend your API credit. This
file lists what was checked, what was fixed, and what still blocks a public
launch. Nothing has been deployed and no hosting infrastructure was added.

Reviewed on 2026-12-09 against the code in this repository. Items marked
"checked" were read in the code; items marked "not tested" need a real
hosting environment.

## 1. Fixed in this milestone

| Issue | Fix |
|---|---|
| No template for the settings the app reads | Added `.env.example` (placeholder values only; `.env` stays ignored). |
| Uncaught errors would show a full stack trace, with server file paths, in the browser | `.streamlit/config.toml` now sets `showErrorDetails = "type"`. The full trace still goes to the server's terminal. |
| An error message could show the server's full folder path (and the Windows user name), for example the saved raw-reply path or a file that already exists | `app/messages.py` now keeps only the file name. The raw-reply message names the file and the `data/insights` folder instead of the full path. Library upload errors go through the same filter. |

## 2. Environment variables and secrets (checked)

| Variable | Required | Used by |
|---|---|---|
| `DEEPSEEK_API_KEY` | Yes, for answers, comparisons, matrix and evidence checks | `agent/rag.py` |
| `DEEPSEEK_BASE_URL` | No (default in `agent/rag.py`) | `agent/rag.py` |
| `DEEPSEEK_MODEL` | No (default in `agent/rag.py`) | `agent/rag.py`, `app/matrix.py` |

- Values already in the environment win over `.env`, so a host's secret
  store works without shipping a `.env` file.
- `.env` is gitignored and is not tracked. No key-like strings are in tracked
  files. Error text is rewritten by the app so it never contains a key.
- If the real key was ever pasted into a chat, log or screenshot, revoke and
  replace it before deploying.
- Tavily web search is planned but not implemented, so no Tavily key exists.

## 3. Local filesystem assumptions (checked)

All state lives in folders next to the code, all gitignored:

| Folder | Holds | If it is lost |
|---|---|---|
| `uploads/<document id>/` | The original PDFs | Papers can no longer be re-read; the index stays but the page count shows Unknown. |
| `chroma_db/` | ChromaDB vectors and the document index | The library appears empty and every paper must be uploaded again. |
| `data/summary_cache/` | Saved paper summaries | Summaries are requested again, which costs money. |
| `data/insights/` | Saved comparisons shown on Reports | Reports disappear. |
| `data/synthesis/`, `data/eval/` | Raw replies and evaluation output from scripts | Developer data only. |

Hosting needs a **persistent volume** for the four project folders. Container
platforms with ephemeral disks (most free tiers) would lose everything on
every restart. Paths are fixed relative to the code and cannot be moved by a
setting yet.

## 4. Concurrency and persistence (checked, not load tested)

- ChromaDB is opened with a local `PersistentClient` on every call. That is
  fine for one app process. It is **not** safe to run several replicas against
  the same `chroma_db/` volume.
- There is no locking around uploads. Two people uploading at once in one
  process are handled by Chroma's own SQLite locking, but this was not tested.
- Backups: copy all four folders together while the app is stopped.

## 5. Privacy and data exposure

- **There is no login and no per-user separation.** Every visitor sees the
  whole library, every saved report and every cached summary. This is the main
  blocker for a public deployment.
- Uploaded text and your questions are sent to an external AI service
  (DeepSeek). Check that provider's terms for retention, training use and where
  data is processed before accepting other people's documents.
- At your request the interface no longer names the provider; the sidebar says
  "external services". A public site should have a privacy notice that names
  the processor and says what is stored. **Decision needed.**
- Saved reports hold the question, paper names and model output indefinitely.
  There is no delete button and no retention rule.
- PDF and model text are untrusted: model output is escaped or shown as plain
  text, uploaded file names are sanitised, and files are stored under the
  document's hash and never overwritten (all checked in the code and tests).
- ChromaDB telemetry is off (`anonymized_telemetry=False`) and Streamlit usage
  statistics are off.

## 6. Cost and abuse controls

- Anyone who can open the app can trigger paid requests: up to
  `papers + 2` per Analyze Research and one per uncached paper in the matrix.
- Existing caps help but do not replace limits: 100,000 characters per paper
  and in total for a comparison, and saved results are reused.
- There is no rate limit, no per-user quota and no spending cap in the app.
  Set a spending limit on the API account as well.

## 7. Timeouts and failure handling (checked)

- Each AI request times out after 60 seconds (`REQUEST_TIMEOUT_SECONDS`).
  The OpenAI client may retry; worst case for one call is a few minutes.
- A comparison of N papers runs up to N+2 requests **one after another inside a
  single page run**. That can take several minutes. Reverse proxies and
  platforms often close idle or long connections (commonly 60 seconds), which
  would interrupt the run. Not tested behind a proxy.
- Failures are caught and shown as plain messages; results already paid for
  are saved first, so an interruption does not repeat them.

## 8. Dependencies and Python

- CLAUDE.md specifies Python 3.13; the environment is 3.13.17.
  `requirements.txt` pins exact versions and `pip check` reports no conflicts.
- `numpy` and `httpx2` are imported by the tests but not listed in
  `requirements.txt`. They arrive through other packages today. Listing them
  would make the file honest; this needs your OK because it touches
  dependencies.
- `pytest` sits in the same file as runtime packages, so a production image
  would install it too. Splitting it out is optional.
- `sentence-transformers` brings in PyTorch, which makes images multiple
  gigabytes and slow to build.

## 9. Resources and memory (not measured)

- The embedding model (`all-MiniLM-L6-v2`) is downloaded from the model hub on
  first use, so the first upload needs outbound internet or a pre-filled cache,
  and is slow. It runs on the CPU.
- Expect around a gigabyte of memory for the model plus Python, more during
  indexing. Small free hosting tiers may not be enough. Not measured.
- Uploads are limited to 20 MB, but **there is no page-count or processing
  time limit**. A large or hostile PDF could use a lot of CPU and memory in
  PyMuPDF. A limit would change indexing behaviour, so I did not add one.
  **Decision needed.**

## 10. Streamlit configuration (checked)

- `server.address = "localhost"` makes the app unreachable from other machines.
  Correct for local use; a host must override it (command-line flag or its own
  setting) and put the app behind HTTPS.
- `maxUploadSize = 20` must match `MAX_UPLOAD_BYTES` in `app/library.py`.
- XSRF protection and CORS are at Streamlit's secure defaults. The proxy must
  pass WebSocket connections.
- `toolbarMode = "minimal"` hides the Deploy button.

## 11. Remaining blockers before a public launch

1. No authentication or per-user data separation.
2. No rate limiting, quota or spending protection for paid API calls.
3. Persistent storage is required and nothing is set up for it; a single
   instance only.
4. Long synchronous analysis runs may be cut off by a proxy.
5. No privacy notice, retention policy or document deletion.
6. No page-count or time limit for uploaded PDFs.

## 12. Decisions for you

- Who is the audience? A personal portfolio demo with a public read-only
  sample library is a very different task from letting visitors upload.
  The first is much closer to ready.
- Should visitors have accounts, or should the public demo disable uploads and
  use a fixed sample set?
- Name the AI provider in a privacy notice, or keep the generic wording?
- Add a PDF page limit, and what value?
- Add `numpy` and `httpx2` to `requirements.txt`, and split test packages out?
- Which hosting platform? It decides the volume, memory, timeout and Docker
  questions above.

## 13. Recommended next steps

1. Choose the audience (above); everything else follows from it.
2. For a demo: ship a fixed sample library, turn uploads off, set an API
   spending cap, and host on a platform with a persistent volume and at least
   2 GB of memory.
3. For real users: add authentication and move per-user data into separate
   folders (or a database) before anything else.
4. Test a long analysis behind the real proxy and raise its timeout.
5. Run the test suite in CI on every change (no CI is configured yet).
