"""
graph.py
--------
The LangGraph state machine that ties RAG, web search, plain LLM
answering and the Insurance Trend Analyzer together behind one router.

    START
      |
      v
  [input_guard] <- PII guardrail: redacts personal data in the question; blocks card/Aadhaar
      |            numbers (blocked -> END with a refusal; see guardrails.py)
      v
   [router]    <- Groq decides rag / web / llm / trends from the question + a short
      |           catalog of your documents. No document search yet. (see router.py)
      |
  +-----------+-----------+----------+
  |           |           |          |
  v           |           |          |
 [retrieve]   |           |          |  <- hybrid search (vector + BM25 keywords), ONLY on the rag route
  |           |           |          |
  v           v           v          v
 [rag] ----> [web]      [llm]     [trends]   <- trends: Tavily news -> insurance_trends
  |                                  |          pipeline (see trend_node.py)
  |  documents didn't answer? -> web (or llm if there is no Tavily key)
  |                                  |
  +-----+-----------+-----------+----+
        |
        v
  [output_guard] <- PII guardrail: masks personal data in the answer and its sources
        |
        v
       END

Router-first: questions that don't need your documents never embed the
question or touch ChromaDB. If the router picks rag but the retrieved text
doesn't answer the question, the rag node hands it to web search (or general
knowledge) instead of replying "not found" -- so a wrong rag guess is cheap.

Each node reads/writes a shared `GraphState` dict. Nodes only ever
return the keys they change -- LangGraph merges those into the running
state, so e.g. `route`/`route_reason` set by the router node are still
present in the final state even though the rag/web/llm nodes never touch
those keys themselves.
"""

from typing import Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from rag_pipeline import RAGPipeline, SYSTEM_PROMPT as RAG_SYSTEM_PROMPT
from candidate_filter import match_candidates
from router import Router
from web_search import TavilySearch
from trend_node import TrendAnalyzer
from guardrails import describe, guard_text
from config import config


class GraphState(TypedDict, total=False):
    question: str
    rag_hits: list[dict]
    best_distance: Optional[float]
    matched_candidates: list[str]
    route: str
    route_reason: str
    answer: str
    sources: list[dict]
    trends: list[dict]          # set by the trends node: the analyzer's trend objects
    trend_data_source: str      # set by the trends node: live Tavily results or sample data
    guard_input: list[dict]     # PII found in the question: [{"type", "action", "count"}]
    guard_output: list[dict]    # PII found in the answer/sources
    guard_blocked: bool         # True -> the question was refused by input_guard
    catalog_docs: int           # how many documents the router's catalog listed
    rag_fallback: bool          # True -> rag found nothing useful; the question went to web/llm


WEB_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the web search \
results provided below.

Rules:
- Only use information found in the search results. Do not use outside knowledge.
- If the results don't answer the question, say so clearly. Do not make anything up.
- Cite the source title when you use information from it.
- Be concise and direct.
"""

# The rag node's prompt: the usual RAG rules plus a NOT_FOUND signal, so the graph can tell
# "the documents don't answer this" apart from a real answer, and fall back to web/llm.
NOT_FOUND = "NOT_FOUND"
FOUND_BY = {"both": "meaning + keywords", "meaning": "meaning", "keyword": "keywords"}  # hybrid search tags
RAG_CHECKED_PROMPT = RAG_SYSTEM_PROMPT + (
    "- IMPORTANT, this overrides the rule about saying you couldn't find it: if the context does "
    f"not contain the information needed to answer the question at all, reply with exactly {NOT_FOUND} "
    "and nothing else. If it answers the question even partly, answer with what it contains.\n"
)

LLM_SYSTEM_PROMPT = """You are a helpful, direct assistant. Answer using your own general knowledge.
Be concise and clear. If the question needs current/real-time information you can't know, say so \
rather than guessing.
"""


class RAGRouterGraph:
    """
    Builds and runs the compiled LangGraph. Wraps a single RAGPipeline
    instance (so the embedding model, ChromaDB collection, and Groq
    client are all loaded once and reused across every node) plus a
    Router and a TavilySearch instance.
    """

    def __init__(self, pipeline=None, web_search=None, router=None, trend_analyzer=None):
        # The optional arguments exist so tests can pass in fakes; normal use passes nothing.
        self.pipeline = pipeline or RAGPipeline()  # loader, chunker, embedder, vector_store, groq_client
        self.web_search = web_search or TavilySearch()
        self.router = router or Router(
            groq_client=self.pipeline.groq_client,
            web_search_enabled=self.web_search.enabled,
        )
        self.trend_analyzer = trend_analyzer or TrendAnalyzer(
            groq_client=self.pipeline.groq_client,
            web_search=self.web_search,
        )
        self.compiled = self._build_graph()

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------
    def _input_guard_node(self, state: GraphState) -> dict:
        """Runs first. Replaces state["question"] with a cleaned version, so personal data
        never reaches ChromaDB, Groq or Tavily. Card/Aadhaar numbers stop the run."""
        if not config.GUARDRAILS_ENABLED:
            return {"guard_input": [], "guard_blocked": False}
        result = guard_text(state["question"], config.PII_INPUT_RULES)
        update = {"question": result.text, "guard_input": result.findings, "guard_blocked": result.blocked}
        if result.blocked:
            blocked_types = describe([f for f in result.findings if f["action"] == "block"])
            update.update({
                "route": "blocked",
                "route_reason": f"Guardrail: the question contained sensitive personal data ({blocked_types}).",
                "answer": ("🛡️ I didn't process this message because it contains sensitive personal data "
                           "(such as a card or Aadhaar number). Please remove it and ask again; "
                           "I never need these numbers to answer."),
                "sources": [],
            })
        return update

    def _output_guard_node(self, state: GraphState) -> dict:
        """Runs last on every path. Masks personal data in the answer and in each source."""
        if not config.GUARDRAILS_ENABLED:
            return {"guard_output": []}
        rules = config.PII_OUTPUT_RULES
        answer = guard_text(state.get("answer", ""), rules)
        totals: dict[tuple, int] = {}
        for f in answer.findings:
            totals[(f["type"], f["action"])] = totals.get((f["type"], f["action"]), 0) + f["count"]
        sources = []
        for s in state.get("sources") or []:
            # Every text field of a source is checked (label, detail, title, snippet, meta);
            # only the machine fields below are left as they are.
            cleaned = dict(s)
            for key, value in s.items():
                if key in ("kind", "found_by", "url") or not isinstance(value, str):
                    continue
                checked = guard_text(value, rules)
                for f in checked.findings:
                    totals[(f["type"], f["action"])] = totals.get((f["type"], f["action"]), 0) + f["count"]
                cleaned[key] = checked.text
            sources.append(cleaned)
        text = answer.text
        if answer.blocked:
            text = "🛡️ This answer was withheld because it contained sensitive personal data."
        findings = [{"type": t, "action": a, "count": n} for (t, a), n in totals.items()]
        return {"answer": text, "sources": sources, "guard_output": findings}

    def _retrieve_node(self, state: GraphState) -> dict:
        hits, matched_candidates = self.pipeline.retrieve_smart(state["question"], top_k=config.TOP_K)
        distances = [h["distance"] for h in hits if h.get("distance") is not None]
        best_distance = min(distances) if distances else None  # keyword-only hits have no distance
        return {"rag_hits": hits, "best_distance": best_distance,
                "matched_candidates": matched_candidates or state.get("matched_candidates") or []}

    def _router_node(self, state: GraphState) -> dict:
        """Decides the route BEFORE any document search, from a one-line-per-document catalog."""
        catalog = getattr(self.pipeline, "catalog", None)
        catalog_text = catalog.as_prompt_text(config.ROUTER_CATALOG_MAX_DOCS) if catalog else ""
        candidates = getattr(self.pipeline, "candidates", None)
        matched = match_candidates(state["question"], candidates.known_names()) if candidates else []
        decision = self.router.decide(state["question"], catalog_text, matched)
        return {"route": decision["route"], "route_reason": decision["reason"],
                "matched_candidates": matched, "catalog_docs": len(catalog) if catalog else 0}

    def _fallback(self, state: GraphState, why: str) -> dict:
        """The documents didn't answer: hand the question to web search (or the LLM)."""
        target = "web" if self.web_search.enabled else "llm"
        then = "searching the web instead" if target == "web" else "answering from general knowledge instead"
        return {"route": target, "rag_fallback": True, "answer": "", "sources": [],
                "route_reason": f"{state.get('route_reason', '')} Then: {why}, so {then}.".strip()}

    def _rag_node(self, state: GraphState) -> dict:
        hits = state.get("rag_hits") or []
        # A question about a named person stays on that person's documents: no web fallback.
        can_fall_back = config.RAG_FALLBACK_ENABLED and not state.get("matched_candidates")
        if not hits:
            if can_fall_back:
                return self._fallback(state, "the document search returned nothing")
            return {
                "answer": "I couldn't find any relevant information in your documents -- "
                          "have you ingested any PDFs yet?",
                "sources": [],
            }

        context = self.pipeline._build_context(hits)
        answer = self.pipeline._generate_answer(state["question"], context, system_prompt=RAG_CHECKED_PROMPT)
        if (answer or "").strip().strip("*`'\" ").upper().startswith(NOT_FOUND):
            if can_fall_back:
                return self._fallback(state, "the retrieved document excerpts didn't answer the question")
            answer = "I couldn't find that in your documents."
        sources = []
        for h in hits:
            candidate = h["metadata"].get("candidate_name")
            who = f"{candidate} -- " if candidate and candidate != "Unknown" else ""
            sources.append({
                "label": f"{who}{h['metadata'].get('source', 'unknown')} (page {h['metadata'].get('page', '?')})"
                         + (f" · found by {FOUND_BY[h['found_by']]}" if h.get("found_by") in FOUND_BY else ""),
                "detail": h["content"],
                # structured fields for the chat's source cards
                "kind": "pdf",
                "title": f"{who}{h['metadata'].get('source', 'unknown')}",
                "meta": f"p. {h['metadata'].get('page', '?')}",
                "found_by": h.get("found_by"),
            })
        return {"answer": answer, "sources": sources, "rag_fallback": False}

    def _web_node(self, state: GraphState) -> dict:
        results = self.web_search.search(state["question"])
        if not results:
            reason = (
                "Web search isn't configured (no TAVILY_API_KEY set)."
                if not self.web_search.enabled
                else "The web search returned no results for this question."
            )
            return {"answer": f"I couldn't look this up. {reason}", "sources": []}

        blocks, sources = [], []
        for i, r in enumerate(results, start=1):
            blocks.append(f"[Source {i}: {r['title']} ({r['url']})]\n{r['content']}")
            sources.append({"label": r["title"], "detail": r["url"], "kind": "web", "title": r["title"],
                            "url": r["url"], "snippet": (r.get("content") or "")[:300]})
        context = "\n\n---\n\n".join(blocks)

        response = self.pipeline.groq_client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": WEB_SYSTEM_PROMPT},
                {"role": "user", "content": f"Search results:\n{context}\n\nQuestion: {state['question']}"},
            ],
            temperature=config.GROQ_TEMPERATURE,
            max_tokens=config.GROQ_MAX_TOKENS,
        )
        return {"answer": response.choices[0].message.content, "sources": sources}

    def _llm_node(self, state: GraphState) -> dict:
        response = self.pipeline.groq_client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": state["question"]},
            ],
            temperature=config.GROQ_TEMPERATURE,
            max_tokens=config.GROQ_MAX_TOKENS,
        )
        return {"answer": response.choices[0].message.content, "sources": []}

    def _trends_node(self, state: GraphState) -> dict:
        # Tavily news/reddit results -> Insurance Trend Analyzer -> one Groq-written answer.
        # TrendAnalyzer.run() never raises; it falls back to sample data / plain text.
        return self.trend_analyzer.run(state["question"])

    # ------------------------------------------------------------------
    # Graph wiring
    # ------------------------------------------------------------------
    def _route_selector(self, state: GraphState) -> str:
        return state["route"]

    def _input_guard_selector(self, state: GraphState) -> str:
        return "blocked" if state.get("guard_blocked") else "continue"

    def _after_rag(self, state: GraphState) -> str:
        return state["route"] if state.get("rag_fallback") else "done"

    def _build_graph(self):
        graph = StateGraph(GraphState)

        graph.add_node("input_guard", self._input_guard_node)
        graph.add_node("router", self._router_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("rag", self._rag_node)
        graph.add_node("web", self._web_node)
        graph.add_node("llm", self._llm_node)
        graph.add_node("trends", self._trends_node)
        graph.add_node("output_guard", self._output_guard_node)

        graph.add_edge(START, "input_guard")
        graph.add_conditional_edges(
            "input_guard",
            self._input_guard_selector,
            {"continue": "router", "blocked": END},
        )
        # Router first: only the rag route searches the documents.
        graph.add_conditional_edges(
            "router",
            self._route_selector,
            {"rag": "retrieve", "web": "web", "llm": "llm", "trends": "trends"},
        )
        graph.add_edge("retrieve", "rag")
        # rag either answered, or found nothing useful and hands the question to web / llm.
        graph.add_conditional_edges(
            "rag",
            self._after_rag,
            {"done": "output_guard", "web": "web", "llm": "llm"},
        )
        for answer_node in ("web", "llm", "trends"):
            graph.add_edge(answer_node, "output_guard")
        graph.add_edge("output_guard", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, question: str) -> dict:
        """Run the graph end-to-end for one question. Returns the final GraphState as a dict."""
        return self.compiled.invoke({"question": question})

    def run_streaming(self, question: str):
        """
        Same execution as run(), but yields (node_name, node_update) as
        EACH node finishes, instead of blocking until the whole graph is
        done. This is what makes a UI able to show "retrieve finished ->
        router finished -> rag finished" live, node by node, rather than
        only the final answer appearing after a pause.

        Uses LangGraph's own streaming (stream_mode="updates"), so this
        reflects the graph's REAL execution order -- not a simulated or
        hardcoded animation.
        """
        for step in self.compiled.stream({"question": question}, stream_mode="updates"):
            for node_name, update in step.items():
                yield node_name, update

    def get_mermaid(self) -> str:
        """Auto-generated Mermaid diagram source of the actual compiled graph."""
        return self.compiled.get_graph().draw_mermaid()


if __name__ == "__main__":
    # Quick manual test: python graph.py
    router_graph = RAGRouterGraph()

    print("--- Mermaid diagram source ---")
    print(router_graph.get_mermaid())

    for q in ["What is the CGPA?", "What's the capital of France?", "Latest news about Groq",
              "What's trending in insurance this week?"]:
        result = router_graph.run(q)
        print(f"\nQ: {q}")
        print(f"Route: {result['route']} ({result['route_reason']})")
        print(f"A: {result['answer']}")
