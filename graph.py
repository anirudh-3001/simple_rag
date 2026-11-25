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
  [retrieve]   <- always runs ChromaDB similarity search first (cheap)
      |
      v
   [router]    <- decides: rag / web / llm / trends  (see router.py)
      |
  +-------+--------+---------+
  |       |        |         |
  v       v        v         v
 [rag]  [web]    [llm]    [trends]   <- trends: Tavily news -> insurance_trends pipeline
  |       |        |         |          (see trend_node.py)
  +---+---+--------+---------+
      |
      v
  [output_guard] <- PII guardrail: masks personal data in the answer and its sources
      |
      v
     END

Each node reads/writes a shared `GraphState` dict. Nodes only ever
return the keys they change -- LangGraph merges those into the running
state, so e.g. `route`/`route_reason` set by the router node are still
present in the final state even though the rag/web/llm nodes never touch
those keys themselves.
"""

from typing import Optional, TypedDict

from langgraph.graph import StateGraph, START, END

from rag_pipeline import RAGPipeline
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


WEB_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the web search \
results provided below.

Rules:
- Only use information found in the search results. Do not use outside knowledge.
- If the results don't answer the question, say so clearly. Do not make anything up.
- Cite the source title when you use information from it.
- Be concise and direct.
"""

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
            label, detail = guard_text(s.get("label", ""), rules), guard_text(s.get("detail", ""), rules)
            for f in label.findings + detail.findings:
                totals[(f["type"], f["action"])] = totals.get((f["type"], f["action"]), 0) + f["count"]
            sources.append({**s, "label": label.text, "detail": detail.text})
        text = answer.text
        if answer.blocked:
            text = "🛡️ This answer was withheld because it contained sensitive personal data."
        findings = [{"type": t, "action": a, "count": n} for (t, a), n in totals.items()]
        return {"answer": text, "sources": sources, "guard_output": findings}

    def _retrieve_node(self, state: GraphState) -> dict:
        hits, matched_candidates = self.pipeline.retrieve_smart(state["question"], top_k=config.TOP_K)
        best_distance = hits[0]["distance"] if hits else None
        return {"rag_hits": hits, "best_distance": best_distance, "matched_candidates": matched_candidates}

    def _router_node(self, state: GraphState) -> dict:
        decision = self.router.decide(
            state["question"],
            state.get("rag_hits"),
            state.get("matched_candidates"),
        )
        return {"route": decision["route"], "route_reason": decision["reason"]}

    def _rag_node(self, state: GraphState) -> dict:
        hits = state.get("rag_hits") or []
        if not hits:
            return {
                "answer": "I couldn't find any relevant information in your documents -- "
                          "have you ingested any PDFs yet?",
                "sources": [],
            }

        context = self.pipeline._build_context(hits)
        answer = self.pipeline._generate_answer(state["question"], context)
        sources = []
        for h in hits:
            candidate = h["metadata"].get("candidate_name")
            who = f"{candidate} -- " if candidate and candidate != "Unknown" else ""
            sources.append({
                "label": f"{who}{h['metadata'].get('source', 'unknown')} (page {h['metadata'].get('page', '?')})",
                "detail": h["content"],
            })
        return {"answer": answer, "sources": sources}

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
            sources.append({"label": r["title"], "detail": r["url"]})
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
        return "blocked" if state.get("guard_blocked") else "retrieve"

    def _build_graph(self):
        graph = StateGraph(GraphState)

        graph.add_node("input_guard", self._input_guard_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("router", self._router_node)
        graph.add_node("rag", self._rag_node)
        graph.add_node("web", self._web_node)
        graph.add_node("llm", self._llm_node)
        graph.add_node("trends", self._trends_node)
        graph.add_node("output_guard", self._output_guard_node)

        graph.add_edge(START, "input_guard")
        graph.add_conditional_edges(
            "input_guard",
            self._input_guard_selector,
            {"retrieve": "retrieve", "blocked": END},
        )
        graph.add_edge("retrieve", "router")
        graph.add_conditional_edges(
            "router",
            self._route_selector,
            {"rag": "rag", "web": "web", "llm": "llm", "trends": "trends"},
        )
        for answer_node in ("rag", "web", "llm", "trends"):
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
