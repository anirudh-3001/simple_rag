"""
graph.py
--------
The LangGraph state machine that ties RAG, web search, and plain LLM
answering together behind one router.

    START
      |
      v
  [retrieve]   <- always runs ChromaDB similarity search first (cheap)
      |
      v
   [router]    <- decides: rag / web / llm  (see router.py)
      |
  +---+---+---------------+
  |       |                |
  v       v                v
 [rag]  [web]            [llm]
  |       |                |
  +---+---+----------------+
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

    def __init__(self):
        self.pipeline = RAGPipeline()  # loader, chunker, embedder, vector_store, groq_client
        self.web_search = TavilySearch()
        self.router = Router(
            groq_client=self.pipeline.groq_client,
            web_search_enabled=self.web_search.enabled,
        )
        self.compiled = self._build_graph()

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------
    def _retrieve_node(self, state: GraphState) -> dict:
        hits, matched_candidates = self.pipeline.retrieve_smart(state["question"], top_k=config.TOP_K)
        best_distance = hits[0]["distance"] if hits else None
        return {"rag_hits": hits, "best_distance": best_distance, "matched_candidates": matched_candidates}

    def _router_node(self, state: GraphState) -> dict:
        decision = self.router.decide(
            state["question"],
            state.get("best_distance"),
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

    # ------------------------------------------------------------------
    # Graph wiring
    # ------------------------------------------------------------------
    def _route_selector(self, state: GraphState) -> str:
        return state["route"]

    def _build_graph(self):
        graph = StateGraph(GraphState)

        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("router", self._router_node)
        graph.add_node("rag", self._rag_node)
        graph.add_node("web", self._web_node)
        graph.add_node("llm", self._llm_node)

        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "router")
        graph.add_conditional_edges(
            "router",
            self._route_selector,
            {"rag": "rag", "web": "web", "llm": "llm"},
        )
        graph.add_edge("rag", END)
        graph.add_edge("web", END)
        graph.add_edge("llm", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, question: str) -> dict:
        """Run the graph end-to-end for one question. Returns the final GraphState as a dict."""
        return self.compiled.invoke({"question": question})

    def get_mermaid(self) -> str:
        """Auto-generated Mermaid diagram source of the actual compiled graph."""
        return self.compiled.get_graph().draw_mermaid()


if __name__ == "__main__":
    # Quick manual test: python graph.py
    router_graph = RAGRouterGraph()

    print("--- Mermaid diagram source ---")
    print(router_graph.get_mermaid())

    for q in ["What is the CGPA?", "What's the capital of France?", "Latest news about Groq"]:
        result = router_graph.run(q)
        print(f"\nQ: {q}")
        print(f"Route: {result['route']} ({result['route_reason']})")
        print(f"A: {result['answer']}")
