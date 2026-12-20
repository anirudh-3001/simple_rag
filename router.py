"""
router.py
---------
The routing brain of the LangGraph pipeline: decides whether a question
should be answered from (1) your ingested PDFs (RAG), (2) a live web
search (Tavily), (3) the LLM's own general knowledge, or (4) the Insurance
Trend Analyzer (trend_node.py), for questions about what is trending in
insurance: topics, public mood, growth and compliance risk.

--- Router-first (current design) ---
The router runs BEFORE any document search. Instead of retrieved chunks, it
is shown a short CATALOG of the collection (catalog.py): one line per PDF
with a summary and topic keywords, written once at ingest time. So:

  - Questions that don't need your documents ("hi", "latest news about
    Groq", "what's trending in insurance") never embed the question and
    never touch ChromaDB.
  - The router prompt stays small: one line per document, capped at
    config.ROUTER_CATALOG_MAX_DOCS, instead of TOP_K chunks of raw text.

The trade-off: the router decides from summaries, not from the actual
text. Two things cover that gap:

  1. The prompt tells it to choose "rag" whenever a listed document could
     plausibly contain the answer (being wrong is cheap, see 2).
  2. The rag node checks the retrieved text. If it doesn't answer the
     question, the graph falls back to web search (or general knowledge)
     on its own -- see graph.py's _rag_node and _after_rag.

--- History: why this file once used retrieve-then-decide ---
An earlier version trusted a raw ChromaDB distance threshold to skip the
classifier. With a handful of PDFs that was unreliable (something is
always "closest", and small embedding models can report small distances
for unrelated text), so unrelated questions went to RAG. It was replaced
by retrieve-then-decide: always retrieve, show the classifier every
retrieved chunk. That routed well but searched the documents for every
single question. The catalog + fallback design keeps the accuracy without
that cost.

The ONE shortcut that bypasses the classifier call is a named-person match
from candidate_filter.py's match_candidates(): an exact string match
against known document owners, trustworthy enough to go straight to RAG.
"""

import json

from config import config

ROUTER_SYSTEM_PROMPT = """You are a routing classifier for a question-answering assistant with FOUR \
possible answer sources. You must pick exactly one.

You are given the user's question and a CATALOG of the user's private document collection: one line \
per document with its file name, owner and a short summary of what it covers. You do NOT see the \
documents' text; decide from the catalog whether one of them could contain the answer.

Choose:
- "rag": the question is about something a document in the catalog could plausibly contain -- its \
subject matches a document's summary or topics (e.g. a leave/HR/insurance policy, an agreement, a \
person's resume), or it refers to "my/our/the company's" policy, documents, agreement or resume. \
When a question fits a catalogued document, choose "rag" even if you are not certain the exact answer \
is in it: if the documents turn out not to answer it, the system automatically retries on web search.
- "trends": the question asks about TRENDS in the INSURANCE industry -- what is trending or being talked \
about, public/customer sentiment or complaints, emerging topics, scams or mis-selling going around, \
competitor campaigns, content formats, or which insurance topics are safe/risky to use in a marketing \
campaign (e.g. "what's trending in insurance", "what are people saying about health insurance claims", \
"any insurance scams going around", "insurance trend report", "is the premium hike backlash growing"). \
This runs a trend analysis over many recent articles/posts.
- "web": NOT about the catalogued documents, NOT an insurance-trends question, AND needs current, \
real-world, or fact-lookup information a live web search would help with -- news, prices, current \
events, specific people/companies/products, recent releases, "who is / what is / when did" questions.
- "llm": NOT about the catalogued documents, AND general-knowledge, conversational, a casual \
greeting/small talk, creative, or reasoning/math -- answerable without looking anything up \
(e.g. "hey how are you", "write me a poem", "what is 12 times 7", "explain how recursion works").

Critical rules:
- A short casual message (greetings, small talk, "how are you", thanks, etc.) is ALWAYS "llm".
- A question about a specific document's content (a policy, an agreement, a resume) is "rag" even if it \
mentions insurance; "trends" is only for what is happening across the insurance market or social media.
- A general concept question ("what is a term insurance plan?") is "llm" unless it asks what the \
user's own document says about it.
- If the catalog is empty, never choose "rag".

Respond with ONLY a JSON object, no other text, in exactly this shape:
{"route": "rag" or "web" or "llm" or "trends", "reason": "<one short plain-English sentence explaining the choice>"}
"""


class Router:
    """
    Decides the route for a question. Takes a Groq client so it reuses
    the same authenticated client the rest of the pipeline already has,
    rather than creating (and re-validating an API key for) a new one.
    """

    def __init__(self, groq_client, web_search_enabled: bool):
        self.groq_client = groq_client
        self.web_search_enabled = web_search_enabled

    def decide(
        self,
        question: str,
        catalog: str | None,
        matched_candidates: list[str] | None = None,
    ) -> dict:
        """Returns {"route": "rag" | "web" | "llm" | "trends", "reason": str}.

        `catalog`: DocumentCatalog.as_prompt_text() -- one line per ingested
        PDF. Empty/None means no documents are ingested.
        `matched_candidates`: names of known document-owners the question
        appears to be about (candidate_filter.match_candidates) -- an exact,
        deterministic string match, so it short-circuits straight to "rag"
        without spending a classifier call.
        """
        if matched_candidates:
            return {
                "route": "rag",
                "reason": (
                    f"Question names {', '.join(matched_candidates)}, who "
                    f"{'is' if len(matched_candidates) == 1 else 'are'} in your ingested "
                    f"documents -- answering from your PDFs, scoped to just "
                    f"{'them' if len(matched_candidates) > 1 else 'that person'}."
                ),
            }

        return self._classify(question, catalog or "")

    def _classify(self, question: str, catalog: str) -> dict:
        catalog_block = catalog or "(No documents have been ingested yet -- the catalog is empty.)"

        try:
            response = self.groq_client.chat.completions.create(
                model=config.ROUTER_MODEL,
                messages=[
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Document catalog:\n{catalog_block}\n\nQuestion: {question}"},
                ],
                temperature=config.ROUTER_TEMPERATURE,
                # If ROUTER_MODEL is a reasoning model (the default openai/gpt-oss-120b),
                # hidden reasoning tokens count against max_tokens; reasoning_effort "low" +
                # include_reasoning False keep this call fast and the JSON from coming back empty.
                max_tokens=300,
                extra_body={"reasoning_effort": "low", "include_reasoning": False},
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            route = parsed.get("route") if parsed.get("route") in ("rag", "web", "llm", "trends") else "llm"
            reason = parsed.get("reason", "Routed by the classifier.")
        except Exception:
            # Never let a bad/failed classification crash the whole graph --
            # default to the safest option (plain LLM, no external dependency).
            route, reason = "llm", "Routing classifier call failed or returned invalid output; defaulted to general knowledge."

        if route == "rag" and not catalog:
            # Safety net: can't answer from documents that don't exist.
            route, reason = "llm", f"{reason} (Overridden: no documents are ingested, so RAG isn't possible.)"

        if route == "trends" and not self.web_search_enabled:
            reason = (f"{reason} (Tavily isn't configured, so the trend analysis will use the "
                      f"offline sample dataset instead of live results.)")

        if route == "web" and not self.web_search_enabled:
            # Graceful degradation: don't crash just because no Tavily key is configured.
            return {
                "route": "llm",
                "reason": f"{reason} (Web search unavailable: no TAVILY_API_KEY configured -- "
                          f"falling back to general knowledge instead.)",
            }

        return {"route": route, "reason": reason}
