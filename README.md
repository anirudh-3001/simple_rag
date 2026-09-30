# PDF Assistant — RAG + Web Search + LLM Router (Groq + ChromaDB + LangGraph)

A modular question-answering system that routes every question to the right
source: your own PDF documents (RAG), a live web search (Tavily), or the
LLM's own general knowledge — decided automatically per question by a
LangGraph router. Built as separate, single-purpose files so each stage is
easy to read, test, and swap out.

## How a question gets answered

```
                              question
                                 │
                                 ▼
                         ┌───────────────┐
                         │   retrieve    │   ChromaDB similarity search
                         │  (always runs)│   against your ingested PDFs
                         └───────┬───────┘
                                 ▼
                         ┌───────────────┐
                         │    router     │   named person in question → rag
                         │               │   (exact match, no LLM call)
                         └───────┬───────┘   otherwise → one classifier call,
                    ┌────────────┼────────────┐  shown the actual retrieved
                    ▼            ▼            ▼  text, picks rag / web / llm
               ┌────────┐   ┌────────┐   ┌────────┐
               │  rag   │   │  web   │   │  llm   │
               │ your   │   │ Tavily │   │ Groq,  │
               │ PDFs   │   │ search │   │ no ctx │
               └───┬────┘   └───┬────┘   └───┬────┘
                    └────────────┼────────────┘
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
rag_pipeline.py → RAGPipeline: retrieval + Groq answer generation, reused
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
| `rag_pipeline.py` | `RAGPipeline` — retrieval + Groq answer generation for the RAG path |
| `candidate_filter.py` | `CandidateRegistry` / `match_candidates` — identifies each document's owner and scopes retrieval by person, so different people's documents never get blended together |
| `router.py` | `Router` — decides rag / web / llm per question ("retrieve-then-decide") |
| `web_search.py` | `TavilySearch` — thin wrapper around the Tavily web search API |
| `graph.py` | `RAGRouterGraph` — the LangGraph graph tying retrieve → router → {rag, web, llm} together |
| `generate_diagram.py` | Prints the current graph's Mermaid diagram source (regenerate anytime the graph changes) |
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

**Option B — command line, no UI:**
```bash
python graph.py
```
This ingests everything in `data/` (via the underlying `RAGPipeline`) and
runs a few sample questions through the full router graph, printing which
route each one took and the answer — good for confirming everything works
end to end without opening a browser.

## How the router decides

1. Every question always runs a ChromaDB similarity search first — this is
   cheap, so there's no reason to skip it.
2. If the question names a person already identified in your ingested
   documents (see the candidate-scoping section below), the router trusts
   that exact match and routes straight to RAG, scoped to that person. No
   LLM call needed — this is a deterministic string match, not a guess.
3. Otherwise, one small, deterministic (`temperature=0`) Groq call decides
   the route — **every time**, not just for "unclear" cases. Critically,
   that call is shown the actual text of the single closest chunk ChromaDB
   found (plus its distance, as a weak hint), and is asked: does this
   excerpt's real content answer the question? If yes → RAG. If no, does
   the question need a live web search (news, prices, current events,
   specific facts) → web. Otherwise (general knowledge, casual
   conversation, reasoning) → plain LLM.
4. If the classifier picks "web" but no `TAVILY_API_KEY` is configured, the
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
- `TAVILY_MAX_RESULTS` — how many web search results get pulled per question
  on the "web" path.
- The first time you run anything that loads the embedding model, it will
  download the model weights from HuggingFace (one-time, needs internet
  access). After that it's cached locally and works offline.
- You may see a one-line `Failed to send telemetry event ...` warning from
  ChromaDB the first time you run it — this is a known cosmetic issue caused
  by a version mismatch in ChromaDB's internal analytics client. It does not
  affect functionality; storage and retrieval both work normally.

## Re-ingesting

If you add/replace PDFs later, click **"Process / Ingest PDFs"** again with
"Rebuild from scratch" checked (default) — this clears the old collection
(and the candidate-name registry described above) and re-embeds everything
so stale chunks don't linger.
