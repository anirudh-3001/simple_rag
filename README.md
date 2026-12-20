# PDF Assistant — RAG + Web Search + LLM + Insurance Trends Router (Groq + ChromaDB + LangGraph)

A modular question-answering system that routes every question to the right
source: your own PDF documents (RAG), a live web search (Tavily), the
LLM's own general knowledge, or the Insurance Trend Analyzer (what's trending
in insurance, built on fresh Tavily results) — decided automatically per
question by a LangGraph router. Built as separate, single-purpose files so each stage is
easy to read, test, and swap out.

## How a question gets answered

```
                              question
                                 │
                                 ▼
                         ┌───────────────┐   PII guardrail: redacts emails/phones/PAN,
                         │  input_guard  │   blocks card/Aadhaar numbers (→ END)
                         └───────┬───────┘
                                 ▼
                         ┌───────────────┐   named person in question → rag (exact match)
                         │    router     │   otherwise one Groq call that reads a short
                         │               │   CATALOG of your documents (one line per PDF),
                         └───────┬───────┘   NOT the documents → rag / web / llm / trends
          ┌─────────────┬────────┴─────┬─────────────┐
          ▼             │              │             │
     ┌──────────┐       │              │             │
     │ retrieve │  ChromaDB search — only on the rag route
     └────┬─────┘       │              │             │
          ▼             ▼              ▼             ▼
     ┌────────┐    ┌────────┐     ┌────────┐    ┌──────────┐
     │  rag   │ ─▶ │  web   │     │  llm   │    │  trends  │
     │ your   │    │ Tavily │     │ Groq,  │    │ Tavily → │
     │ PDFs   │    │ search │     │ no ctx │    │ insurance│
     └───┬────┘    └───┬────┘     └───┬────┘    │ analyzer │
         │  documents didn't answer?  │         └────┬─────┘
         │  → web (or llm, no Tavily) │              │
          └─────────────┴───────┬──────┴──────────────┘
                                 ▼
                         ┌───────────────┐   PII guardrail: masks personal data
                         │ output_guard  │   in the answer and its sources
                         └───────┬───────┘
                                 ▼
                              answer
```

This graph is defined in `graph.py` and its structure can always be
re-diagrammed with `python generate_diagram.py` (prints Mermaid source
straight from the actual compiled graph — never goes stale).

## Pipeline overview (the RAG side)

```
PDF files
   │
   ▼
document.py   → PDFLoader loads each PDF page into a Document object
   │
   ▼
chunker.py    → RecursiveChunker splits Documents into overlapping Chunks
   │             (recursive character splitting: paragraph → line → sentence → word)
   ▼
embedder.py   → HuggingFaceEmbedder turns each Chunk's text into a vector
   │             (BAAI/bge-small-en-v1.5, a small but strong retrieval-tuned model)
   ▼
vector_store.py → ChromaVectorStore stores embedded Chunks in a persistent
   │               local ChromaDB collection (chroma_db/ folder)
   ▼
hybrid.py     → BM25 keyword index + Reciprocal Rank Fusion (hybrid search)
   │
   ▼
rag_pipeline.py → RAGPipeline: hybrid retrieval + Groq answer generation, reused
   │               by the "rag" node in the router graph below
   ▼
router.py     → Router: decides rag / web / llm per question
web_search.py → TavilySearch: live web search for the "web" path
graph.py      → RAGRouterGraph: the LangGraph StateGraph wiring it all together
   ▼
app.py        → Streamlit chat UI on top of the router graph (upload PDFs,
                 ask anything, see which path answered + its sources)
```

## File-by-file

| File | Purpose |
|---|---|
| `config.py` | All settings in one place: chunk size, embedding model, Groq model, router threshold, Tavily settings |
| `document.py` | `Document` / `Chunk` data structures + `PDFLoader` |
| `chunker.py` | `RecursiveChunker` — recursive character text splitting |
| `embedder.py` | `HuggingFaceEmbedder` — sentence-transformers embedding wrapper |
| `vector_store.py` | `ChromaVectorStore` — ChromaDB persistence + similarity search |
| `theme.css`, `ui_components.py`, `.streamlit/config.toml` | The app's look: colour tokens and Streamlit overrides, HTML snippet helpers (route badges, step timeline, KPI strip, trend table, source cards, notices, routing diagram), and the Streamlit theme. No external fonts or CDNs |
| `trend_charts.py` | Category pie and compliance-risk donut shown under every trends answer |
| `hybrid.py` | `BM25Index` keyword search + `reciprocal_rank_fusion` — the keyword half of hybrid search and the merge step |
| `rag_pipeline.py` | `RAGPipeline` — retrieval + Groq answer generation for the RAG path |
| `candidate_filter.py` | `CandidateRegistry` / `match_candidates` — identifies each document's owner and scopes retrieval by person, so different people's documents never get blended together |
| `router.py` | `Router` — decides rag / web / llm / trends per question from the document catalog, before any search |
| `catalog.py` | `DocumentCatalog` — one-line summary + topics per PDF, written at ingest, read by the router |
| `web_search.py` | `TavilySearch` — thin wrapper around the Tavily web search API |
| `graph.py` | `RAGRouterGraph` — the LangGraph graph: input_guard → router → {retrieve → rag, web, llm, trends} → output_guard, with the rag → web/llm fallback |
| `guardrails.py` | PII guardrails: detectors (email, card, Aadhaar, PAN, phone, IP) and strategies (redact / mask / hash / block), used by the `input_guard` and `output_guard` nodes |
| `trend_node.py` | `TrendAnalyzer` — the "trends" path: Tavily news/reddit results → Insurance Trend Analyzer → one Groq-written answer + trend table |
| `insurance_trends/` | The Insurance Trend Analyzer pipeline (from github.com/anirudh-3001/trend), packaged for this project: clustering, OKF rulebook (`knowledge_bundle/`), risk engine, 381-post sample dataset |
| `tests/` | Offline tests for the 4-way router, the trends node and the graph (`python -m pytest tests -q`; no keys or network needed) |
| `generate_diagram.py` | Prints the current graph's Mermaid diagram source (regenerate anytime the graph changes) |
| `view_graph.py` | Renders the compiled graph (`START → input_guard → router → {retrieve → rag / web / llm / trends} → output_guard → END`) as an actual PNG picture — the standard LangGraph `IPython.display` way, with an automatic offline fallback if that needs internet it can't get |
| `flow_diagram.py` | Builds the per-question "which node did this go to" node-by-node diagram (see the app's "🔀 See how this question was routed" expander) |
| `app.py` | Streamlit frontend — chat UI with a per-answer routing badge |

Every file also has a small `if __name__ == "__main__":` block at the
bottom so you can test each stage on its own, e.g. `python document.py`,
`python chunker.py`, `python embedder.py`, `python vector_store.py`,
`python rag_pipeline.py`, `python graph.py`.

## Setup

1. **Install dependencies** (Python 3.10+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Add your Groq API key.** Copy `.env.example` to `.env` and paste in your key:
   ```bash
   cp .env.example .env
   # then edit .env and set GROQ_API_KEY=gsk_...
   ```

3. **(Optional) Add a Tavily API key**, to enable the "web" routing path.
   Sign up free at https://app.tavily.com (no credit card, 1,000 searches/month
   free tier), grab the key from your dashboard, and add it to the same `.env`:
   ```bash
   TAVILY_API_KEY=tvly-...
   ```
   Without this key, the app still works fine — questions that would have
   gone to web search fall back to the plain LLM path instead, and the
   sidebar shows "Web search: disabled" so you always know why.

4. **Add your PDFs.** Drop your PDF files into the `data/` folder
   (or upload them directly through the Streamlit sidebar — either works).

## Running it

**Option A — Streamlit app (recommended):**
```bash
streamlit run app.py
```
Then in the sidebar: upload PDFs (or use the ones already in `data/`),
click **"Process / Ingest PDFs"**, and start asking anything in the chat
box. Each answer shows a small badge (📚 documents / 🌐 web search /
🤖 general knowledge) telling you which path answered it, plus the reason
the router chose that path.

**Watching it happen live, node by node:** while a question is being
answered, an expanded "Processing your question..." status box shows each
node the MOMENT it actually finishes — 🧭 Router (with its real decision
and reason), then 🔍 Retrieve (only on the documents route, with the real
chunk count and distance), then whichever answer node actually ran. This isn't a fake delay or a
pre-scripted animation — it's built on `graph.py`'s `run_streaming()`,
which wraps LangGraph's own `.stream(..., stream_mode="updates")`, so the
UI is reacting to the graph's real execution as it happens. If a step
genuinely takes longer (e.g. a slow web search), that's exactly when its
line appears.

**Demoing the routing to someone else (e.g. your manager):** click **"🔀
See how this question was routed (node-by-node)"** under any answer. It
draws a small diagram — Question → Router → (RAG / Web / LLM / Trends,
only the one actually taken lit up green, the others dimmed and marked
"not taken"; a RAG attempt that fell back is shown as "tried") → Final Answer — labeled with that exact question's real
numbers (how many chunks were retrieved, the router's actual reason,
which person's name it matched if any). It's built fresh per question in
`flow_diagram.py`, and it's plain HTML/CSS with no external script or
internet dependency (unlike `generate_diagram.py`'s Mermaid output), so
it renders reliably even on a locked-down network — worth knowing if
you're demoing live and don't want a diagram that depends on reaching a
CDN at the wrong moment.

**Getting a single static picture of the whole architecture (e.g. to drop
into a slide or email, not just demo live in-app):**
```bash
python view_graph.py
```
This is the standard LangGraph pattern you've probably seen in
tutorials — ask the actual compiled graph object to draw itself:
```python
from IPython.display import Image, display
from generate_diagram import _graph          # the real, already-compiled graph
display(Image(_graph.compiled.get_graph().draw_mermaid_png()))
```
`StateGraph`, `START`, and `END` are the real objects `graph.py` builds
the graph from (see `graph.py`'s `_build_graph()`) — this isn't a
redrawn approximation, it's LangGraph introspecting its own compiled
graph. Run that snippet inside a Jupyter/IPython notebook and the
picture appears inline in the cell, which is a nice way to run one cell
live in front of someone.

The catch: `draw_mermaid_png()` asks a remote service (mermaid.ink) to
actually render the PNG, so it needs outbound internet access — on a
locked-down corporate network (the kind that already intercepted your
pip/HuggingFace downloads earlier) this can simply fail. `view_graph.py`
handles that automatically: it tries the real LangGraph renderer first,
and if that fails, it falls back to drawing the identical shape (same
nodes, same edges, same START/END) itself using Pillow — no internet, no
CDN, always works. Either way you get `graph_diagram.png` in this folder,
and it also calls `IPython.display` for you if you happen to run it
inside a notebook.

**Option B — command line, no UI:**
```bash
python graph.py
```
This ingests everything in `data/` (via the underlying `RAGPipeline`) and
runs a few sample questions through the full router graph, printing which
route each one took and the answer — good for confirming everything works
end to end without opening a browser.

## How the router decides

**Router first, search second.** The router decides before any document
search, so questions that don't need your PDFs ("hi", "latest news about
Groq", "what's trending in insurance?") never embed the question and never
touch ChromaDB.

1. **The catalog.** At ingest time, one Groq call per PDF writes a
   one-sentence summary and a few topic keywords (`catalog.py`, cached in
   `chroma_db/catalog.json`, rebuilt with "Rebuild from scratch"). The router
   is shown this catalog — one line per document — instead of raw chunks.
   With more than `ROUTER_CATALOG_MAX_DOCS` (40) documents it sees the first
   40 lines plus the most common topics of the rest, so the prompt stays
   small however big the collection gets.
2. If the question names a person already identified in your ingested
   documents, the router trusts that exact match and routes straight to RAG,
   scoped to that person. No LLM call needed.
3. Otherwise, one small, deterministic (`temperature=0`) Groq call picks
   rag / web / llm / trends from the question and the catalog. It is told to
   pick rag whenever a catalogued document could plausibly contain the
   answer — being wrong is cheap, see the next step.
4. **Self-correcting rag.** On the rag route, `retrieve` searches ChromaDB
   and the rag node answers from the excerpts. Its prompt asks Groq to reply
   `NOT_FOUND` if the excerpts don't answer the question; the graph then
   hands the question to web search (or general knowledge when there's no
   Tavily key) instead of replying "not found". The chat shows this as
   "your documents didn't answer this ↪️ handing over". Questions about a
   named person never fall back to the web. Switch the fallback off with
   `RAG_FALLBACK_ENABLED=false`.
5. If the classifier picks "web" but no `TAVILY_API_KEY` is configured, the
   router gracefully falls back to the LLM path instead of erroring out.

**Why not a raw distance-number threshold?** An earlier version of this
router tried exactly that: skip the classifier call whenever ChromaDB's
top match was numerically closer than a fixed cutoff. That turned out to
be unreliable — with only a handful of PDFs in the collection, *something*
is always "the closest chunk", and small embedding models can report a
misleadingly small distance for completely unrelated text. That's what
caused totally unrelated questions (a casual "hey, how are you?", or a
news query Tavily should have handled) to get routed straight to RAG and
never reach the web/LLM logic at all. The fix was to stop trusting the
distance number by itself and always let the classifier look at the
actual retrieved content before deciding — one extra fast Groq call per
question, in exchange for routing that's actually correct instead of
occasionally confidently wrong.

That "always retrieve, then decide" design routed well but searched
the documents for every single question. The catalog + self-correcting
rag design above keeps the accuracy without that cost.

## The chat screen

`app.py` uses a custom theme (`theme.css`, `ui_components.py`, `.streamlit/config.toml`):

- A header with live status pills (documents, web search, trends data, guardrails)
- A welcome screen with one suggested question per route
- A live step timeline per answer: one row per graph node, streamed as it finishes, with timings
- Route badge and the router's reason; notices when personal data was removed or masked,
  when the documents didn't answer and the question went to the web, and when a question is blocked
- Trends answers: a KPI strip, a trend table with growth, mood bars and risk chips, a category pie
  and a compliance-risk donut
- Source cards (PDF and page with "found by meaning / keywords / both", or the web page) and an
  expandable routing diagram

Everything is local CSS and inline SVG icons, so it renders on networks that block CDNs.
Run `streamlit run app.py` from the project folder so `.streamlit/config.toml` is picked up.

## Hybrid search (on the rag route)

Vector search finds chunks with the same **meaning** ("how much time off do I get?"
finds "Annual Leave: 24 days"), but it is weak at **exact tokens**: policy numbers
like `HR-POL-017`, names, product codes, rare terms. Keyword search (BM25) is the
opposite. So `retrieve` runs both:

1. **Vector search**: the top 20 chunks from ChromaDB by embedding similarity.
2. **Keyword search**: the top 20 chunks by BM25 (`hybrid.py`), which scores the words
   a chunk shares with the question and weights rare words more. Codes like
   `HR-POL-017` are indexed whole and in parts, so `POL 017` matches too.
3. **Reciprocal Rank Fusion** merges the two lists: each chunk scores
   `1 / (60 + rank)` in every list it appears in. It uses ranks only, so a cosine
   distance never has to be compared with a BM25 score. The top `TOP_K` (4) go to Groq.

Both searches respect the named-person filter, so one person's resume never leaks
into another person's answer. The chat's status line shows how each chunk was found
(by meaning, by keywords, or both), and so do the sources.

The BM25 index is kept in memory, built from the chunks already in ChromaDB on the
first search and rebuilt after each ingest. Pure Python, nothing extra to install.
It is comfortable up to tens of thousands of chunks; for millions, a search engine
with built-in BM25 (Elasticsearch / OpenSearch) is the next step.
Set `HYBRID_SEARCH=false` in `.env` for vector-only search.

## The insurance trends route

Questions about **what's happening in the insurance market** ("what's trending in
insurance?", "any insurance scams going around?", "are people complaining about
premium hikes?", "which insurance topics are risky for a campaign?") go to the
`trends` node:

1. **Collect** — Tavily news searches over the last month for the question itself plus
   8 insurance topics (`TRENDS_QUERIES` in `config.py`), and one search restricted to
   reddit.com. Each result becomes a "post": title + snippet, publish date, relevance
   score. About 10 Tavily credits per question (free plan: 1,000/month).
2. **Analyze** — the Insurance Trend Analyzer (`insurance_trends/`) cleans the texts,
   drops off-topic ones, scores sentiment, groups similar items (TF-IDF + KMeans), and
   labels each group with a category and compliance risk (HIGH / MEDIUM / LOW / NONE)
   from its rulebook in `insurance_trends/knowledge_bundle/`. Growth = last 7 days vs
   the 7 days before.
3. **Answer** — one Groq call answers the user's question from that trend report only,
   flags HIGH-risk trends as "do not use in campaigns", and a trend table is appended.
   Sources list the articles behind the top trends.

No `TAVILY_API_KEY`, or fewer than 8 usable results → the analysis runs on the 381-post
sample dataset instead, and the answer says so. If Groq fails, a plain summary + table is
shown. The node never crashes the chat.

**Good to know:** Tavily returns web/news articles (and reddit threads), not a social media
firehose, so "volume" means *articles found*, not *people posting*. Set
`TRENDS_ENGINE=groq` in `.env` to also have Groq write each trend's headline (slower:
one extra Groq call per trend).

## PII guardrails

Two extra nodes protect personal data on every question:

- **`input_guard`** (first node) cleans the question **before** it reaches ChromaDB, Groq or
  Tavily. Card and Aadhaar numbers stop the run with a polite refusal (`blocked → END`); emails,
  phone numbers, PAN and IP addresses are replaced with `[REDACTED_EMAIL]` etc.
- **`output_guard`** (last node, after rag / web / llm / trends) masks personal data in the
  answer and its sources: `r***@example.com`, `******3210`, `****-****-****-1234`,
  `XXXX XXXX 1234`.

| Type | Detection | Question (default) | Answer (default) |
|---|---|---|---|
| credit_card | 13–19 digits, **Luhn** checksum | block | mask |
| aadhaar | 12 digits, **Verhoeff** checksum | block | mask |
| pan | `AAAAA9999A` format | redact | mask |
| email | standard address format | redact | mask |
| phone | Indian mobile, or `+country code` numbers | redact | mask |
| ip | valid IPv4 | redact | (not checked) |

The checksums keep false positives low: amounts, dates, policy numbers and random 12/16-digit
IDs are not flagged. Change the rules in `config.py` (`PII_INPUT_RULES`, `PII_OUTPUT_RULES`):
each type takes `redact`, `mask`, `hash` (`<email:5f2a9c1b>`, same input → same hash),
`block` or `keep`. **Your PDFs include resumes with contact details:** if your users should see
those in full, set `"email": "keep"` and `"phone": "keep"` in `PII_OUTPUT_RULES`. Turn everything
off with `GUARDRAILS_ENABLED=false` in `.env`.

The strategy names mirror LangChain's `PIIMiddleware`. That middleware only plugs into
LangChain's `create_agent()`; this project is a hand-built LangGraph `StateGraph`, so the same
idea is implemented as two graph nodes. They are deterministic regex + checksum rules: no extra
API call and no added latency. Limits: names and street addresses are not detected (that needs an
NLP model such as Microsoft Presidio), and the ingested PDFs themselves still contain the data;
the guardrails control what goes out to external services and what is shown.

## Multiple people's documents in one collection (no more cross-contamination)

If you ingest several different people's resumes/CVs (or any documents that
are each "about" a different named person) into the same collection, plain
similarity search has a real weakness: an embedding model measures *meaning*,
not *identity*. Two different people's "Education: B.Tech, CGPA: 8.9" lines
look almost identical to it. So a question like "what is Anirudh's CGPA?"
could retrieve someone else's CGPA chunk instead — not because the LLM made
something up, but because retrieval handed it the wrong person's fact with
high confidence. That's the bug that was reported and this section fixes.

The fix, all in `candidate_filter.py` plus small hooks in `rag_pipeline.py`
and `router.py`:

1. **At ingestion**, each unique source PDF is identified once (one cheap
   Groq call, cached to `chroma_db/candidates.json` so it's never repeated)
   and every chunk from that file is tagged with a `candidate_name` field.
   If the LLM can't confidently extract a name, a distinct fallback name is
   derived from the filename instead — so every document still ends up in
   its own bucket even in the worst case; no two different files are ever
   merged into the same identity.
2. **At query time**, before any embedding search runs, the question is
   checked locally (plain string matching, no LLM call, cannot fail) for a
   known person's name. If it names someone, retrieval is scoped with a
   ChromaDB metadata filter to *only* that person's chunks — a wrong-person
   chunk is filtered out before similarity search even sees it, regardless
   of how close its embedding looks. Naming two people (a comparison
   question) scopes retrieval to the union of both. Naming nobody falls
   back to plain search across everyone, with the system prompt instructed
   to never blend facts across differently-named people and to answer
   per-person, clearly labeled, when more than one shows up in the context.
3. **The router** treats a named-person match as an even stronger signal
   than retrieval distance — it routes straight to RAG, scoped to that
   person, without spending an extra classifier call.

You'll see this in the app as: a "🧑‍💼 People identified in your documents"
list in the sidebar (so you can sanity-check names were extracted
correctly), and a "🎯 Focused on: ..." caption under any answer where a
question named someone.

**Important:** chunks stored *before* this feature existed have no
`candidate_name` metadata. Click **"Rebuild from scratch"** (the sidebar
checkbox, on by default) the next time you ingest so every chunk gets
re-tagged — otherwise old chunks won't be scoped correctly and could still
surface across people.

*(Why not LangSmith / LangChain's hosted tracing UI for this?* It would
show you individual retrieval calls after the fact, but it needs its own
account/API key and doesn't fix the underlying retrieval behavior — it's a
debugger, not a cure. The sidebar list and the "Focused on" badge above give
you the practical visibility — who the system knows about, and whether it
locked onto someone for a given question — without adding another service
to set up.)

## Notes / things you can tune (all in `config.py`)

- `CHUNK_SIZE` / `CHUNK_OVERLAP` — bigger chunks give the LLM more context per
  retrieved passage but reduce precision; 1000/150 characters is a reasonable
  default for dense text.
- `EMBEDDING_MODEL_NAME` — defaults to `BAAI/bge-small-en-v1.5`. It's small
  (~130MB), runs fine on CPU, and is trained specifically for retrieval, which
  is why it was chosen over general-purpose sentence embedders for this
  RAG use case. Swap in any other `sentence-transformers`-compatible
  HuggingFace model name if you want to experiment (e.g. a larger
  `BAAI/bge-base-en-v1.5` for slightly better quality at more compute cost).
- `GROQ_MODEL` — the main answer-writing model. If Groq deprecates or
  renames a model, just change this one line (or set the `GROQ_MODEL`
  environment variable) — check available models at
  https://console.groq.com/docs/models.
- `ROUTER_MODEL` — the model used for the router's classification call,
  separate from `GROQ_MODEL` in case you want to point it at something
  smaller/cheaper/faster later. Defaults to the same model as `GROQ_MODEL`.
  This call now runs on every question (see "How the router decides"
  above), so if you ever want to trade a little accuracy for speed/cost,
  this is the knob to point at a smaller model.
- `TOP_K` — how many chunks get retrieved per question.
- `HYBRID_SEARCH` — `true` (default): vector + BM25 keyword search merged with RRF; `false`: vector only.
- `HYBRID_CANDIDATES` / `RRF_K` — hits each method contributes before fusion (20) and the RRF constant (60).
- `TAVILY_MAX_RESULTS` — how many web search results get pulled per question
  on the "web" path.
- The first time you run anything that loads the embedding model, it will
  download the model weights from HuggingFace (one-time, needs internet
  access). After that it's cached locally and works offline.
- You may see a one-line `Failed to send telemetry event ...` warning from
  ChromaDB the first time you run it — this is a known cosmetic issue caused
  by a version mismatch in ChromaDB's internal analytics client. It does not
  affect functionality; storage and retrieval both work normally.

## Tests

```bash
pip install pytest
python -m pytest tests -q
```

Fakes stand in for Groq, Tavily and the embedding model, so the tests are free and offline.
They cover all four routes through the real compiled graph, the router's handling of the
new route, Tavily-to-post conversion, the sample-data fallback, compatibility of the trend
analyzer with the pinned `groq==0.13.1` and `tavily-python==0.8.4`, and the PII guardrails
(detectors, checksums, each strategy, blocking before any node runs, redaction reaching the
router/LLM, masking of answers and sources, and the off switch).
The router-first tests check that only the rag route searches ChromaDB, that the router
sees the document catalog, the rag → web/llm fallback (and when it must not happen), the
catalog cache and size cap, and that a collection ingested before the catalog existed
still gets one. The UI tests check the HTML helpers and that every text field of a source is
masked. The hybrid search tests check BM25 ranking, the person filter, RRF
merging, and that hybrid retrieval finds an exact policy code that vector search misses.

## Re-ingesting

If you add/replace PDFs later, click **"Process / Ingest PDFs"** again with
"Rebuild from scratch" checked (default) — this clears the old collection
(and the candidate-name registry described above) and re-embeds everything
so stale chunks don't linger.
