"""
router.py
---------
The routing brain of the LangGraph pipeline: decides whether a question
should be answered from (1) your ingested PDFs (RAG), (2) a live web
search (Tavily), or (3) the LLM's own general knowledge.

--- Why this file no longer uses a raw distance-threshold shortcut ---
The original version tried a "retrieve-then-decide" shortcut: if
ChromaDB's top match was numerically close enough (distance <=
RAG_DISTANCE_THRESHOLD), it trusted that number alone and skipped
straight to RAG, without ever looking at what the retrieved text
actually said. That shortcut turned out to be unreliable in practice --
raw embedding distance for a SMALL document collection (a handful of
PDFs) is not a trustworthy "is this actually relevant" signal on its
own: with few chunks to compare against, something is always going to
be "the closest one", and small embedding models can report a
misleadingly small distance for completely unrelated text (a known
weakness called embedding-space anisotropy). That's what caused totally
unrelated questions ("hey, how are you?", "what's the news today?") to
get routed straight to RAG and never even reach the web/LLM logic.

The fix: the router now ALWAYS makes one small, cheap, deterministic
(temperature=0) Groq call to decide the route -- but, critically, that
call is shown the ACTUAL TEXT of the top retrieved chunk, not just its
distance number. The model is explicitly told to only choose "rag" if
that excerpt's content really answers the question, never because a
distance number looked small. This trades one extra fast Groq call per
question (previously skipped for "confident" matches) for routing that
is actually correct, which is worth it at this project's scale -- a
wrong-but-fast answer is worse than a right one that took an extra
~0.3s.

The ONE remaining shortcut that still bypasses this classifier call is a
named-person match from candidate_filter.py's match_candidates() -- that
is a deterministic, exact string match against known document owners
(not a fuzzy numeric guess), so it's trustworthy enough to short-circuit
on its own.
"""

import json

from config import config

ROUTER_SYSTEM_PROMPT = """You are a routing classifier for a question-answering assistant with THREE \
possible answer sources. You must pick exactly one.

You are given the user's question, and the single most similar excerpt ChromaDB found in their \
private document collection (via embedding search), plus how close a match it was (a distance \
number -- lower means more textually similar). Use that distance only as a weak hint, never as proof \
by itself -- what matters is whether the excerpt's ACTUAL CONTENT answers the question.

Choose:
- "rag": the excerpt shown below genuinely contains information that answers the question (e.g. the \
question asks about a person, fact, or topic that excerpt actually discusses).
- "web": the excerpt does NOT answer the question, AND the question needs current, real-world, or \
fact-lookup information a live web search would help with -- news, prices, current events, specific \
people/companies/products, recent releases, "who is / what is / when did" style factual questions.
- "llm": the excerpt does NOT answer the question, AND the question is general-knowledge, \
conversational, a casual greeting/small talk, creative, or reasoning/math -- answerable from general \
training knowledge without looking anything up (e.g. "hey how are you", "write me a poem", \
"what is 12 times 7", "explain how recursion works").

Critical rule: a short casual message (greetings, small talk, "how are you", thanks, etc.) is ALWAYS \
"llm" -- never "rag", no matter how small the distance number looks. Distance alone never justifies \
"rag"; only the excerpt's actual content does.

Respond with ONLY a JSON object, no other text, in exactly this shape:
{"route": "rag" or "web" or "llm", "reason": "<one short plain-English sentence explaining the choice>"}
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
        rag_hits: list[dict] | None,
        matched_candidates: list[str] | None = None,
    ) -> dict:
        """Returns {"route": "rag" | "web" | "llm", "reason": str}.

        `rag_hits`: the chunks ChromaDB retrieved for this question (top
        hit's actual CONTENT is shown to the classifier -- see module
        docstring for why we no longer trust a bare distance number).
        `matched_candidates`: names of known document-owners the question
        appears to be about (see candidate_filter.match_candidates) -- an
        exact, deterministic string match, so it still short-circuits
        straight to "rag" without spending a classifier call.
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

        return self._classify(question, rag_hits or [])

    def _classify(self, question: str, rag_hits: list[dict]) -> dict:
        top_hit = rag_hits[0] if rag_hits else None

        if top_hit is None:
            excerpt_block = "(No documents have been ingested yet, or the collection is empty -- there is no excerpt to show.)"
        else:
            excerpt_block = (
                f"Distance: {top_hit['distance']:.3f} (lower = more textually similar; a weak hint only)\n"
                f"Excerpt:\n{top_hit['content'][:800]}"
            )

        try:
            response = self.groq_client.chat.completions.create(
                model=config.ROUTER_MODEL,
                messages=[
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Retrieved excerpt from the document collection:\n{excerpt_block}\n\nQuestion: {question}"},
                ],
                temperature=config.ROUTER_TEMPERATURE,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            route = parsed.get("route") if parsed.get("route") in ("rag", "web", "llm") else "llm"
            reason = parsed.get("reason", "Routed by the classifier.")
        except Exception:
            # Never let a bad/failed classification crash the whole graph --
            # default to the safest option (plain LLM, no external dependency).
            route, reason = "llm", "Routing classifier call failed or returned invalid output; defaulted to general knowledge."

        if route == "rag" and top_hit is None:
            # Safety net: can't answer from documents that don't exist,
            # regardless of what the classifier said.
            route, reason = "llm", f"{reason} (Overridden: no documents are ingested, so RAG isn't possible.)"

        if route == "web" and not self.web_search_enabled:
            # Graceful degradation: don't crash just because no Tavily key is configured.
            return {
                "route": "llm",
                "reason": f"{reason} (Web search unavailable: no TAVILY_API_KEY configured -- "
                          f"falling back to general knowledge instead.)",
            }

        return {"route": route, "reason": reason}
