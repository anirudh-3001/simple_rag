"""
router.py
---------
The routing brain of the LangGraph pipeline: decides whether a question
should be answered from (1) your ingested PDFs (RAG), (2) a live web
search (Tavily), or (3) the LLM's own general knowledge.

Strategy used: "retrieve-then-decide". ChromaDB retrieval is cheap and
already happens for every question (see graph.py's retrieve node), so we
look at how *confident* that retrieval was before deciding anything else:

  - Strong match (best chunk's distance <= RAG_DISTANCE_THRESHOLD)
    -> trust it, route straight to RAG. No extra LLM call needed.
  - Weak or no match
    -> the retrieval alone can't tell us what the question actually needs,
       so we make one small, cheap, deterministic (temperature=0) LLM call
       to classify: does this need a live web search, or is it a plain
       general-knowledge / conversational / reasoning question?

This keeps the common case (a question about your documents) fast and
free of an extra LLM round-trip, while still handling everything else
intelligently rather than guessing with keyword rules.
"""

import json

from config import config

FALLBACK_ROUTER_SYSTEM_PROMPT = """You are a routing classifier for a question-answering assistant.

The user's question was checked against their private document collection first, and it was NOT a \
good match there (see the note below) -- so it will NOT be answered from those documents. Your only \
job is to decide which of the two remaining options is the better way to answer it:

- "web": the question needs current, real-world, or fact-lookup information that a live web search \
would help with -- e.g. news, prices, current events, specific people/companies/products, recent \
releases, "who is / what is / when did" style factual questions.
- "llm": the question is general-knowledge, conversational, creative, or reasoning/math -- something \
answerable well from general training knowledge without needing to look anything up right now \
(e.g. "write me a poem", "what is 12 times 7", "explain how recursion works", "help me phrase an email").

Respond with ONLY a JSON object, no other text, in exactly this shape:
{"route": "web" or "llm", "reason": "<one short plain-English sentence explaining the choice>"}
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
        best_distance: float | None,
        matched_candidates: list[str] | None = None,
    ) -> dict:
        """Returns {"route": "rag" | "web" | "llm", "reason": str}.

        `matched_candidates`: names of known document-owners the question
        appears to be about (see candidate_filter.match_candidates). A
        named-person match is treated as an even stronger signal than
        embedding distance -- if the question names someone whose document
        you've ingested, it's almost certainly meant to be answered from
        their document, so this short-circuits straight to "rag" without
        even checking the distance threshold or spending a classifier call.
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

        if best_distance is not None and best_distance <= config.RAG_DISTANCE_THRESHOLD:
            return {
                "route": "rag",
                "reason": (
                    f"Found a strong match in your documents "
                    f"(distance {best_distance:.3f} ≤ threshold {config.RAG_DISTANCE_THRESHOLD}) "
                    f"-- answering from your PDFs."
                ),
            }

        return self._classify_fallback(question, best_distance)

    def _classify_fallback(self, question: str, best_distance: float | None) -> dict:
        match_note = (
            "The document search returned no results at all (nothing has been ingested yet, "
            "or the collection is empty)."
            if best_distance is None
            else f"The closest document match had distance {best_distance:.3f}, which is too weak "
                 f"to be considered relevant (threshold is {config.RAG_DISTANCE_THRESHOLD})."
        )

        try:
            response = self.groq_client.chat.completions.create(
                model=config.ROUTER_MODEL,
                messages=[
                    {"role": "system", "content": FALLBACK_ROUTER_SYSTEM_PROMPT + f"\n\nNote: {match_note}"},
                    {"role": "user", "content": question},
                ],
                temperature=config.ROUTER_TEMPERATURE,
                max_tokens=150,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            route = parsed.get("route") if parsed.get("route") in ("web", "llm") else "llm"
            reason = parsed.get("reason", "Routed by the fallback classifier.")
        except Exception:
            # Never let a bad/failed classification crash the whole graph --
            # default to the safest option (plain LLM, no external dependency).
            route, reason = "llm", "Routing classifier call failed or returned invalid output; defaulted to general knowledge."

        if route == "web" and not self.web_search_enabled:
            # Graceful degradation: don't crash just because no Tavily key is configured.
            return {
                "route": "llm",
                "reason": f"{reason} (Web search unavailable: no TAVILY_API_KEY configured -- "
                          f"falling back to general knowledge instead.)",
            }

        return {"route": route, "reason": reason}
