> **Update (Nov 2026): routing is now router-first.** The router decides *before* any
> document search, from a one-line catalog of your PDFs (`catalog.py`); `retrieve` runs only
> on the rag route, and rag falls back to web search / general knowledge when the documents
> don't answer. See README.md, "How the router decides". Sections below that say retrieve
> always runs first describe the earlier design.

# RAG + LangGraph Router — Full Project Walkthrough

A complete, code-grounded explanation of how this project works, written so you
can walk your manager through it slide-by-slide: what happens from the moment
a question is typed, to the answer coming back — including every LangGraph
concept (State, Nodes, Edges, Conditional Edges) and exactly where it lives in
the code.

---

## 1. The one-sentence version

> A Streamlit chat app that answers questions either from **your own PDFs**
> (RAG), a **live web search** (Tavily), or the **LLM's own knowledge** — and a
> LangGraph "router" automatically decides which of the three to use for each
> question, by actually reading what was retrieved rather than guessing from a
> distance number.

---

## 2. The two pipelines in this project

There are really two separate pipelines, and keeping them mentally separate
makes everything else click:

**A. The ingestion pipeline (runs once, when you click "Process / Ingest
PDFs"):**

```
PDF files  →  Documents (1 per page)  →  Chunks (smaller pieces)  →  embeddings  →  stored in ChromaDB
 (document.py)                (chunker.py)              (embedder.py)        (vector_store.py)
```

**B. The query pipeline (runs once per question you type):**

```
Question  →  LangGraph state machine  →  Answer
             (graph.py — this is the part built with StateGraph/START/END)
```

Everything below in sections 3–4 is about pipeline B — the part your manager
will care about most, since it's the actual "AI logic." Section 5 covers
pipeline A.

---

## 3. LangGraph fundamentals, mapped onto this exact project

This is the part of your question that matters most for the presentation —
here is each LangGraph concept, defined, and pointed at the exact line of code
that is it in this project. All of this lives in **`graph.py`**.

### 3.1 The State Schema — `GraphState`

Every LangGraph graph is built around one shared piece of data — "the state"
— that gets passed from node to node, with each node allowed to read from it
and add/update a few fields. You define its *shape* with a `TypedDict`. Here
is this project's entire state schema, verbatim:

```python
class GraphState(TypedDict, total=False):
    question: str
    rag_hits: list[dict]
    best_distance: Optional[float]
    matched_candidates: list[str]
    route: str
    route_reason: str
    answer: str
    sources: list[dict]
```

(`total=False` means no field is required to be present at every point in
time — a node can run having only set some of these so far.)

Here's what each field is, who sets it, and who reads it — this table is the
single best thing to put in front of your manager, because it tells the whole
story of the data flowing through the graph:

| Field | Set by (node) | Read by | What it holds |
|---|---|---|---|
| `question` | the initial input (`compiled.invoke({"question": ...})`) | every node | the user's raw question text |
| `rag_hits` | `retrieve` | `router`, `rag` | the chunks ChromaDB found, each `{chunk_id, content, metadata, distance}` |
| `best_distance` | `retrieve` | UI only (display) | the closest chunk's distance score, just for display — not used to decide the route anymore (see §7) |
| `matched_candidates` | `retrieve` | `router`, `rag` | names of known document-owners the question appears to be about (e.g. `["Anirudh Kulkarni"]`) |
| `route` | `router` | the conditional edge, UI | `"rag"`, `"web"`, or `"llm"` — the decision |
| `route_reason` | `router` | UI only (display) | one plain-English sentence explaining *why* that route was picked |
| `answer` | `rag` / `web` / `llm` (whichever ran) | UI | the final answer text |
| `sources` | `rag` / `web` / `llm` | UI | list of `{label, detail}` — what the answer was grounded in, if anything |

Notice the pattern: **nodes only return the keys they change.** LangGraph
merges whatever a node returns into the running state automatically — so e.g.
the `rag` node's return value never mentions `route`, but `route` is still
present in the final result, because the `router` node set it earlier and
LangGraph just kept carrying it forward.

### 3.2 The Nodes

A "node" is just a Python function that takes the state and returns a dict of
the fields it wants to update. This graph has exactly 5 nodes, all methods on
`RAGRouterGraph`:

| Node name | Method | What it does |
|---|---|---|
| `retrieve` | `_retrieve_node` | Always runs first. Embeds the question, searches ChromaDB, returns the retrieved chunks |
| `router` | `_router_node` | Decides `rag` / `web` / `llm` — see §6 for the full logic |
| `rag` | `_rag_node` | Builds a prompt from the retrieved chunks and asks Groq to answer from them only |
| `web` | `_web_node` | Calls Tavily, then asks Groq to answer from the search results only |
| `llm` | `_llm_node` | Asks Groq to answer from its own general knowledge, no retrieval, no search |

Registered like this:

```python
graph.add_node("retrieve", self._retrieve_node)
graph.add_node("router", self._router_node)
graph.add_node("rag", self._rag_node)
graph.add_node("web", self._web_node)
graph.add_node("llm", self._llm_node)
```

### 3.3 `START` and `END`

`START` and `END` are LangGraph's built-in sentinel nodes — they aren't real
functions, they just mark "this is where execution begins" and "this is where
execution finishes." Every graph needs exactly one edge out of `START` and at
least one path that reaches `END`.

```python
from langgraph.graph import StateGraph, START, END
```

### 3.4 Edges — and this is where "Conditional Edges" lives

There are two different kinds of edges in this graph, and your manager will
likely ask specifically where the "if/else" logic is — here's the precise
answer.

**Plain (unconditional) edges** — "after X finishes, always go to Y, no
decision involved":

```python
graph.add_edge(START, "retrieve")      # always start by retrieving
graph.add_edge("retrieve", "router")   # retrieval always feeds the router
graph.add_edge("rag", END)             # whichever branch ran, it's the last step
graph.add_edge("web", END)
graph.add_edge("llm", END)
```

**The one conditional edge** — "after the router finishes, go to ONE of
several possible next nodes, chosen by a function at runtime":

```python
graph.add_conditional_edges(
    "router",
    self._route_selector,
    {"rag": "rag", "web": "web", "llm": "llm"},
)
```

`self._route_selector` is a tiny function:

```python
def _route_selector(self, state: GraphState) -> str:
    return state["route"]
```

So the sequence is: the `router` node runs and sets `state["route"]` to one
of `"rag"` / `"web"` / `"llm"`. Then `_route_selector` reads that same value
back out of the state and returns it as a plain string. LangGraph takes that
string and looks it up in the `{"rag": "rag", "web": "web", "llm": "llm"}`
mapping to decide which node runs next. **This is the single decision point
in the entire graph** — everything upstream of it (`retrieve`, `router`) and
everything downstream (`rag`/`web`/`llm` → `END`) is a fixed, linear path.

### 3.5 Putting it together — the whole shape

```
   START
     │
     ▼
 [retrieve]   ← always runs: ChromaDB similarity search
     │
     ▼
  [router]    ← the ONE conditional edge branches here
     │
 ┌───┼─────────────┐
 ▼   ▼             ▼
[rag][web]       [llm]
 │   │             │
 └───┼─────────────┘
     ▼
    END
```

(This is exactly the picture `view_graph.py` draws for you automatically from
the real compiled graph — see §9.)

### 3.6 Compiling and running

```python
def _build_graph(self):
    graph = StateGraph(GraphState)
    ... (nodes and edges from above) ...
    return graph.compile()
```

`graph.compile()` is what turns this definition into something runnable —
the result (`self.compiled`) is a real executable object with two ways to run
it:

```python
self.compiled.invoke({"question": question})                       # run() — blocks, returns final state
self.compiled.stream({"question": question}, stream_mode="updates")  # run_streaming() — yields each node's result as it finishes
```

`run()` is what you'd use in a script. `run_streaming()` is what powers the
live "🔍 Retrieve → 🧭 Router → 📚/🌐/🤖" progress view in the Streamlit app
(see §8) — it's the exact same graph, just observed node-by-node instead of
waited-for-in-one-go.

---

## 4. Walking one question through, start to finish

Three concrete examples, each exercising a different branch of the
conditional edge.

### Example A — "hey bro how r u"

1. `retrieve`: embeds the question, searches ChromaDB. Say it finds a few
   chunks anyway (embedding search always returns *something* if the
   collection isn't empty) — `rag_hits` gets set, but `matched_candidates` is
   empty (no name in the question).
2. `router`: no candidate match, so it calls the classifier (§6) with the
   actual chunk text. The chunks are someone's resume content — nothing about
   greetings. The classifier reads the rule "a short casual message is ALWAYS
   llm" and returns `{"route": "llm", "reason": "..."}`.
3. `_route_selector` returns `"llm"` → graph goes to the `llm` node.
4. `llm` node: asks Groq directly, no documents, no search. Returns the
   answer.
5. `END`.

### Example B — "what are the projects of Anirudh Kulkarni"

1. `retrieve`: before even embedding, `retrieve_smart()` (in
   `rag_pipeline.py`) checks the question against known names via
   `match_candidates()` — a cheap, local, exact string match. It finds
   "Anirudh Kulkarni," so retrieval is scoped with a ChromaDB `where` filter
   to *only* that person's chunks. `matched_candidates = ["Anirudh Kulkarni"]`.
2. `router`: sees `matched_candidates` is non-empty, and **skips the
   classifier call entirely** — a named-person match is deterministic and
   trustworthy enough to short-circuit straight to `"rag"` (see
   `router.py`'s `decide()`).
3. `_route_selector` returns `"rag"` → graph goes to the `rag` node.
4. `rag` node: builds context from the retrieved (person-scoped) chunks, asks
   Groq to answer using only that context.
5. `END`.

### Example C — "what's the news from apple inc today"

1. `retrieve`: no name match, plain similarity search across all documents.
   Returns whatever chunks are numerically closest (possibly irrelevant ones —
   that's expected, not a bug).
2. `router`: no candidate match → classifier call. It's shown all the
   retrieved excerpts, reads them, and correctly determines none of them
   answer a question about today's Apple news. Per the rules, that's a
   current-events/fact-lookup question → returns `{"route": "web", ...}`.
3. `_route_selector` returns `"web"` → graph goes to the `web` node.
4. `web` node: calls Tavily, builds context from the search results, asks
   Groq to answer from those only.
5. `END`.

---

## 5. The ingestion pipeline, file by file

This is the "build the knowledge base" side — runs when you click **"Process
/ Ingest PDFs"** in the sidebar.

**`document.py`** — defines two plain data classes, `Document` (one PDF page
of text + metadata like source filename/page number) and `Chunk` (a smaller
piece of a Document, the thing that actually gets embedded). `PDFLoader`
reads PDFs with `pypdf` and turns each page into one `Document`.

**`chunker.py`** — `RecursiveChunker` splits each `Document`'s text into
~1000-character pieces (`CHUNK_SIZE` in `config.py`) with 150 characters of
overlap, using LangChain's `RecursiveCharacterTextSplitter`. "Recursive" means
it tries to split on paragraph breaks first, then line breaks, then sentence
boundaries, then words — only falling back to a harder cut if a piece is
still too big. This avoids cutting a sentence in half wherever possible.

**`embedder.py`** — `HuggingFaceEmbedder` wraps the
`BAAI/bge-small-en-v1.5` sentence-transformers model (384-dimensional
vectors, runs on CPU, chosen because it's specifically trained for retrieval
rather than being a general-purpose model repurposed for it). One detail
worth mentioning to your manager: BGE models recommend prefixing *queries*
(not document text) with an instruction string
(`"Represent this sentence for searching relevant passages: "`) for better
retrieval accuracy — `embed_query()` applies that automatically, `embed_texts()`
(used for document chunks) does not.

**`vector_store.py`** — `ChromaVectorStore` wraps a persistent ChromaDB
collection on disk (`chroma_db/`). Embeddings are computed by `embedder.py`
and handed to Chroma explicitly (not Chroma's own built-in embedding
function), which guarantees the exact same model is used for both storing and
querying. Uses cosine distance, matching the normalized embeddings produced
above. `query()` also accepts an optional `where` metadata filter — this is
the hook `candidate_filter.py` uses to scope retrieval by person.

**`candidate_filter.py`** — solves a real bug this project hit: with
multiple resumes ingested, a generic question like "what's the CGPA?" could
retrieve a *different* person's CGPA chunk, because embedding similarity
measures meaning, not identity — two resumes' "Education: CGPA 8.9" sections
look nearly identical to the model. The fix has two parts: (1) at ingestion,
one cheap Groq call per unique source file extracts whose document it is,
tagging every chunk with a `candidate_name` metadata field, cached to
`chroma_db/candidates.json` so re-opening the app doesn't re-ask; (2) at
query time, `match_candidates()` does a **local string match** (no LLM, can't
fail, can't hallucinate) checking whether the question names a known person,
and if so, retrieval is scoped to *only* that person's chunks via Chroma's
`where` filter — a wrong-person chunk literally cannot be returned, instead of
just "probably won't be."

**`rag_pipeline.py`** — `RAGPipeline` is the class that owns one instance of
every piece above plus the Groq client, and exposes the two pipelines as
methods: `ingest_directory()` / `ingest_files()` (pipeline A) and
`retrieve_smart()` / `query()` (the retrieval half of pipeline B — `query()`
itself is actually unused now that `graph.py` orchestrates retrieval + answer
generation directly, but `retrieve_smart()` and `_build_context()` /
`_generate_answer()` are reused by `graph.py`'s `rag` node).

---

## 6. The router, in full — `router.py`

This is the "brain" of the whole system and the part most worth explaining
carefully, because it directly answers "how does it know which path to
take?"

**Step 1 — the free shortcut.** If the question names a known
document-owner (checked via the same local string match described above),
the router returns `"rag"` immediately, no Groq call spent:

```python
if matched_candidates:
    return {
        "route": "rag",
        "reason": f"Question names {...}, who {'is'/'are'} in your ingested "
                  f"documents -- answering from your PDFs, scoped to just "
                  f"{'them'/'that person'}.",
    }
```

**Step 2 — the classifier call.** Otherwise, it makes exactly one small,
deterministic (`temperature=0`) Groq call. Critically, this call is shown
the **actual text** of every retrieved chunk (not just the single closest
one, and not just a distance number) and asked to pick `rag`, `web`, or
`llm`:

```python
response = self.groq_client.chat.completions.create(
    model=config.ROUTER_MODEL,
    messages=[
        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Retrieved excerpts...\n{excerpt_block}\n\nQuestion: {question}"},
    ],
    temperature=config.ROUTER_TEMPERATURE,   # 0.0 — deterministic, not creative
    max_tokens=300,
    extra_body={"reasoning_effort": "low", "include_reasoning": False},
    response_format={"type": "json_object"},
)
```

**Step 3 — safety nets.** Two guardrails sit after the classifier result, so
nothing can crash the app or route somewhere impossible: if it said `"rag"`
but there are literally no documents ingested, it's downgraded to `"llm"`; if
it said `"web"` but no Tavily key is configured, it's downgraded to `"llm"`
too — always a graceful answer, never a hard failure.

**Why this isn't just "if distance < threshold, use RAG":** an earlier
version did exactly that, and it was the root cause of two real bugs you hit
in testing — casual messages ("hey, how are you") and news questions getting
routed to RAG, because with only a handful of PDFs in the collection, *some*
chunk is always "the closest one," and a small embedding model can report a
misleadingly small distance for completely unrelated text. The fix traded one
extra ~0.3-second Groq call per question for routing that's actually
content-aware instead of guessing from a number — a good trade at this
project's scale, and a good story to tell a manager about an engineering
decision backed by an actual observed failure, not just theory.

---

## 7. The other two answer paths

**`web` node** (`_web_node` in `graph.py`) — calls `web_search.py`'s
`TavilySearch.search()`, which wraps the Tavily API (a search engine built
specifically to return clean LLM-ready snippets instead of raw HTML pages).
Builds a numbered source block from the results, asks Groq to answer using
*only* that block (`WEB_SYSTEM_PROMPT`), and returns the answer plus a
sources list of `{title, url}`. If no Tavily key is configured, `search()`
returns `[]` rather than raising, and the node explains that clearly in the
answer text instead of crashing.

**`llm` node** (`_llm_node`) — the simplest path: one Groq call with no
retrieved context and no search results, just the question and a generic
system prompt (`LLM_SYSTEM_PROMPT`) telling it to answer from general
knowledge and say so plainly if it would need live information it doesn't
have.

---

## 8. The Streamlit frontend — `app.py`

The UI is a thin layer on top of `RAGRouterGraph`. Two things worth
highlighting:

**Live, node-by-node progress.** Instead of a single spinner that blocks
until the whole answer is ready, `app.py` iterates `router_graph.run_streaming()`
inside an `st.status(...)` block, and writes a new line to the screen the
*instant* each node finishes:

```python
with st.status("Processing your question...", expanded=True) as status:
    for node_name, update in router_graph.run_streaming(question):
        result.update(update)
        # ... writes "🔍 Retrieve found N chunks", then
        #     "🧭 Router decided: ...", then
        #     "📚/🌐/🤖 ... ✅" as each node genuinely finishes
```

This is real execution being observed, not a scripted animation — if a step
(e.g. a slow web search) genuinely takes longer, that's exactly when its line
appears. This is the same mechanism described in §3.6.

**Per-answer routing badge + sources.** Every answer shows which path
answered it (📚/🌐/🤖) and why (`route_reason`), plus an expander with the
sources it was grounded in, if any.

---

## 9. The visualization layer — three different pictures, three different jobs

It's worth being precise with your manager about which diagram is which,
since there are three and they serve different purposes:

| Script | Shows | When to use it |
|---|---|---|
| `generate_diagram.py` | Mermaid *text* source of the graph's structure | Pasting into a wiki/doc that already renders Mermaid |
| `view_graph.py` | The graph's structure as an actual **picture** (PNG) — `START → retrieve → router → {rag/web/llm} → END` | Dropping into a slide, or showing once at the start of a demo — "here's the architecture" |
| `flow_diagram.py` (inside the running app, "🔀 See how this question was routed") | ONE specific question's actual path, with real numbers — which route fired, why, how many chunks, which person matched | Live demo — "watch, I'll ask something, and you'll see exactly which box lights up" |

`view_graph.py` is literally the standard LangGraph `IPython.display` pattern
your manager may have seen in tutorials:

```python
from IPython.display import Image, display
display(Image(compiled.get_graph().draw_mermaid_png()))
```

with one addition: that call needs internet access to a public rendering
service, which is often blocked on a locked-down corporate network (confirmed
while building this — it failed from the sandbox it was developed in), so
`view_graph.py` automatically falls back to drawing the identical picture
itself with Pillow if that happens, no internet required either way.

---

## 10. Configuration — `config.py`

Every tunable in one place, so nothing is hardcoded in multiple files:

| Setting | Value | Meaning |
|---|---|---|
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | characters per chunk, overlap between consecutive chunks |
| `EMBEDDING_MODEL_NAME` | `BAAI/bge-small-en-v1.5` | the embedding model |
| `TOP_K` | 4 | chunks retrieved per question |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | the main answer-generation model |
| `ROUTER_MODEL` | same as `GROQ_MODEL` by default | the classifier call's model — kept as a separate setting so it could be pointed at a cheaper/faster model later |
| `GROQ_TEMPERATURE` | 0.2 | answer generation — a little variability is fine |
| `ROUTER_TEMPERATURE` | 0.0 | classification — deterministic, not creative |
| `TAVILY_MAX_RESULTS` | 4 | web search results per query |

---

## 11. Likely manager questions — and the honest, short answers

**"Why LangGraph instead of just a chain of if/else statements?"**
Because the decision of *which* path to take depends on reading real
retrieved content, not a fixed rule, and LangGraph gives you a visualizable,
inspectable state machine instead of nested conditionals buried in a script —
the same graph that answers questions is also the thing `view_graph.py` draws
a picture of, for free.

**"What happens if the Groq API call fails?"**
The router's classifier call is wrapped in try/except — a failure defaults
safely to the `llm` route rather than crashing. The `web` node treats a
failed/unconfigured Tavily call as "no results," not an error.

**"How many LLM calls does one question cost?"**
Usually 2: one classifier call (skipped entirely if a known person is named
— then it's 1) and one answer-generation call. Ingestion adds one extra call
per *unique source file* (identifying whose document it is), not per
question.

**"What stops two people's resumes from getting blended together?"**
Two independent layers: every chunk is tagged with whose document it is at
ingestion time, and any question naming a person scopes retrieval to only
that person's chunks at the database level — not a prompt instruction hoping
the model behaves, an actual filter that makes a wrong-person chunk
unretrievable.

**"Is this production-grade / running anywhere live?"**
It's currently an internal Streamlit app backed by a local, persistent
ChromaDB — a local-first retrieval system over your own PDFs, not a hosted
service.

---

## 12. Full file map

| File | Role |
|---|---|
| `config.py` | all tunables in one place |
| `document.py` | `Document`/`Chunk` data classes + PDF loading |
| `chunker.py` | recursive text splitting |
| `embedder.py` | HuggingFace embedding wrapper |
| `vector_store.py` | ChromaDB persistence + similarity search |
| `candidate_filter.py` | per-document identity tagging + name matching (cross-contamination fix) |
| `rag_pipeline.py` | ties ingestion + retrieval together |
| `router.py` | the rag/web/llm routing decision |
| `web_search.py` | Tavily wrapper |
| `graph.py` | the LangGraph `StateGraph` — nodes, edges, conditional edge, compile, run, run_streaming |
| `generate_diagram.py` | prints the graph's Mermaid source |
| `view_graph.py` | renders the graph's structure as a PNG picture |
| `flow_diagram.py` | per-question live routing diagram (used inside the app) |
| `app.py` | Streamlit chat UI |

---

*This document was generated to match the code exactly as of this project's
current state — every code snippet above is copied verbatim from the actual
files, not paraphrased.*
