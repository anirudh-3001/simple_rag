"""
router.py
---------
The routing brain of the LangGraph pipeline: decides whether a question
should be answered from (1) your ingested PDFs (RAG), (2) a live web
search (Tavily), (3) the LLM's own general knowledge, or (4) the Insurance
Trend Analyzer (trend_node.py), for questions about what is trending in
insurance: topics, public mood, growth and compliance risk.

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

--- Second fix: show the classifier ALL retrieved chunks, not just #1 ---
An earlier version of this file showed the classifier only rag_hits[0] --
the single closest chunk. That broke multi-section documents: a resume
has an Education chunk, a Projects chunk, a Skills chunk, etc. as SEPARATE
chunks. If someone asks "what are Anirudh's projects" and the *Education*
chunk happens to embed slightly closer to the question (because it also
mentions the name), the classifier would only ever see that one
irrelevant chunk, correctly notice it doesn't mention any projects, and
wrongly conclude the documents don't cover this -- sending it to web
search even though the Projects chunk was sitting right there as hit #2
or #3. The fix is to show the classifier every retrieved chunk (there are
only a handful, TOP_K of them), not just the closest one, so it can
actually check all of them before deciding nothing relevant was found.
"""

import json

from config import config

ROUTER_SYSTEM_PROMPT = """You are a routing classifier for a question-answering assistant with FOUR \
possible answer sources. You must pick exactly one.

You are given the user's question, and SEVERAL excerpts ChromaDB retrieved from the private document \
collection (via embedding search), each with a distance number (lower = more textually similar -- a \
weak hint only, never proof by itself). Documents are often split into multiple chunks (e.g. a \
resume's Education, Projects, and Skills sections are usually separate chunks) -- READ EVERY EXCERPT \
SHOWN, not just the first one, before deciding nothing relevant was found. The answer you need might \
be in excerpt #2 or #3 even if excerpt #1 looks unrelated.

Choose:
- "trends": the question asks about TRENDS in the INSURANCE industry -- what is trending or being talked \
about, public/customer sentiment or complaints, emerging topics, scams or mis-selling going around, \
competitor campaigns, content formats, or which insurance topics are safe/risky to use in a marketing \
campaign (e.g. "what's trending in insurance", "what are people saying about health insurance claims", \
"any insurance scams going around", "insurance trend report", "is the premium hike backlash growing"). \
This runs a trend analysis over many recent articles/posts; choose it even if one excerpt mentions insurance.
- "rag": ANY of the excerpts shown below genuinely contains information that answers the question.
- "web": NONE of the excerpts answer the question, it is NOT an insurance-trends question, AND it needs current, real-world, or \
fact-lookup information a live web search would help with -- news, prices, current events, specific \
people/companies/products, recent releases, "who is / what is / when did" style factual questions.
- "llm": NONE of the excerpts answer the question, AND the question is general-knowledge, \
conversational, a casual greeting/small talk, creative, or reasoning/math -- answerable from general \
training knowledge without looking anything up (e.g. "hey how are you", "write me a poem", \
"what is 12 times 7", "explain how recursion works").

Critical rules:
- A short casual message (greetings, small talk, "how are you", thanks, etc.) is ALWAYS "llm" -- \
never "rag", no matter how small any distance number looks.
- Distance alone never justifies "rag"; only an excerpt's actual content does.
- A question about a specific document's content (a policy, an agreement, a resume) is "rag" even if it \
mentions insurance; "trends" is only for what is happening across the insurance market or social media.
- Before choosing "web" or "llm", double check EVERY excerpt shown -- not just the closest one -- \
actually fails to answer the question.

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
        rag_hits: list[dict] | None,
        matched_candidates: list[str] | None = None,
    ) -> dict:
        """Returns {"route": "rag" | "web" | "llm" | "trends", "reason": str}.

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
        if not rag_hits:
            excerpt_block = "(No documents have been ingested yet, or the collection is empty -- there are no excerpts to show.)"
        else:
            # Show EVERY retrieved chunk, not just the closest one -- see
            # module docstring for why (multi-section documents like
            # resumes split the answer across several chunks, and the
            # single closest one isn't always the one with the answer).
            blocks = []
            for i, hit in enumerate(rag_hits, start=1):
                blocks.append(
                    f"[Excerpt {i} -- distance {hit['distance']:.3f}]\n{hit['content'][:800]}"
                )
            excerpt_block = "\n\n".join(blocks)

        try:
            response = self.groq_client.chat.completions.create(
                model=config.ROUTER_MODEL,
                messages=[
                    {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Retrieved excerpts from the document collection:\n{excerpt_block}\n\nQuestion: {question}"},
                ],
                temperature=config.ROUTER_TEMPERATURE,
                # See candidate_filter.py's _identify_via_llm for why: if
                # ROUTER_MODEL is a reasoning model (e.g. the default
                # openai/gpt-oss-120b), hidden reasoning tokens eat into
                # max_tokens before the final JSON gets written, and a too-
                # small budget comes back completely empty. reasoning_effort
                # "low" + include_reasoning False keep this call fast and
                # cheap the way a routing classification should be.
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

        if route == "rag" and not rag_hits:
            # Safety net: can't answer from documents that don't exist,
            # regardless of what the classifier said.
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
