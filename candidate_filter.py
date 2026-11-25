"""
candidate_filter.py
--------------------
Fixes the "multiple resumes blended together" problem.

The root cause: an embedding model measures *semantic* similarity, not
*identity*. Two different people's resumes both have a section that reads
like "Education: B.Tech, CGPA: 8.9" -- to the embedding model those two
chunks look almost identical, because they mean almost the same thing. So
when you ask "what is Anirudh's CGPA?" after ingesting five resumes, plain
similarity search can easily hand back someone else's CGPA chunk instead,
and the LLM will confidently (and wrongly) answer with it. That's not
classic hallucination (making something up) -- it's retrieving the right
*kind* of fact from the wrong *person*.

The fix is to stop relying on semantic similarity alone and add an actual
identity axis:

1. At ingestion time, figure out (once per source PDF) whose document this
   is, and tag every chunk from that file with a `candidate_name` metadata
   field. `CandidateRegistry.get_or_identify()` does this: one cheap Groq
   call per unique file, with a guaranteed-distinct fallback name (derived
   from the filename) if the LLM can't confidently extract a name -- so
   every document ends up in its own bucket even in the worst case.

2. At query time, before doing any embedding search, check the question
   itself for a known person's name using cheap local string matching (no
   LLM call, no network, can't fail) via `match_candidates()`. If the
   question names someone, retrieval is scoped with a ChromaDB `where`
   filter to *only* that person's chunks -- so a wrong-person chunk can
   never even be a retrieval candidate, regardless of how similar it looks
   to the embedding model.

This turns "hope the embedding distinguishes people" into "guarantee
retrieval never crosses people when a person is named", which is what
actually fixes the bug -- rather than being a band-aid on top of it.
"""

import json
import os
import re


IDENTIFY_PROMPT = """You will be shown a short excerpt from the start of a document (often a resume/CV, \
but could be anything). Your only job: extract the ONE person's full name this document is primarily \
about or written by, if there is one.

Rules:
- Reply with ONLY the person's full name, nothing else -- no titles, no extra words, no punctuation.
- If there is no clear individual person's name (e.g. it's a company report, a generic document, or \
you genuinely can't tell), reply with exactly: Unknown
- Never guess or invent a name that isn't actually present in the text.

Excerpt:
"""

_FAILURE_MARKERS = ("unknown", "unclear", "n/a", "none", "not available", "not sure")


class CandidateRegistry:
    """
    Persists a mapping of {source_filename: candidate_name} to a small JSON
    file on disk (config.CANDIDATES_FILE), so re-opening the app doesn't
    need to re-identify documents that were already ingested. Reset
    alongside the vector store whenever the collection is rebuilt from
    scratch, so the two never drift out of sync.
    """

    def __init__(self, path: str):
        self.path = path
        self._map: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self._map = json.load(f)
            except (json.JSONDecodeError, OSError):
                self._map = {}

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._map, f, indent=2)

    def get_or_identify(self, source: str, sample_text: str, groq_client) -> str:
        """
        Returns the candidate name for a given source filename, identifying
        it via one Groq call the first time this source is seen, and
        reusing the cached result on every subsequent call (including
        across app restarts, since it's persisted to disk).
        """
        if source in self._map:
            return self._map[source]

        name = self._identify_via_llm(sample_text, groq_client)
        if not name:
            name = self._fallback_name(source)

        self._map[source] = name
        self._save()
        return name

    def _identify_via_llm(self, sample_text: str, groq_client) -> str | None:
        try:
            from config import config

            response = groq_client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You extract a single person's name from text, precisely and cautiously."},
                    {"role": "user", "content": IDENTIFY_PROMPT + sample_text[:1500]},
                ],
                temperature=0.0,
                # NOTE: 200, not a tiny number like 30. GROQ_MODEL defaults to
                # openai/gpt-oss-120b, a REASONING model -- by default it spends
                # tokens on an internal reasoning pass before writing the final
                # answer, and those reasoning tokens count against max_tokens.
                # With max_tokens=30 the reasoning pass alone ate the entire
                # budget and `content` came back completely EMPTY (confirmed by
                # testing against a real resume: extraction was perfect, the
                # name was right there, but the response had nothing in it).
                # extra_body's reasoning_effort/include_reasoning tell the model
                # to skip that overhead for this trivial extraction, and the
                # bigger max_tokens is a safety margin in case a future model
                # swap doesn't honor those fields.
                max_tokens=200,
                extra_body={"reasoning_effort": "low", "include_reasoning": False},
            )
            raw = (response.choices[0].message.content or "").strip()
        except Exception:
            return None

        # Guard against anything that isn't a clean, short, single name --
        # a multi-line ramble or an explicit "I don't know" style answer
        # means extraction failed, so we fall back to the filename instead
        # of trusting a messy/uncertain response.
        if not raw or "\n" in raw or len(raw) > 60:
            return None
        if raw.lower().strip(".") in _FAILURE_MARKERS:
            return None
        return raw

    def _fallback_name(self, source: str) -> str:
        """
        Guarantees every document gets its OWN distinct bucket even when
        name extraction fails -- e.g. "john_resume_2026.pdf" -> "John Resume 2026".
        This is what keeps two unidentifiable documents from ever being
        merged into the same identity, which is the property that actually
        matters for preventing cross-contamination.
        """
        stem = os.path.splitext(os.path.basename(source))[0]
        stem = re.sub(r"[_\-]+", " ", stem)
        return stem.strip().title() or source

    def reset(self) -> None:
        """Clear the registry -- call this alongside vector_store.reset()."""
        self._map = {}
        if os.path.exists(self.path):
            try:
                os.remove(self.path)
            except OSError:
                pass

    def known_names(self) -> list[str]:
        """Deduplicated list of every candidate name identified so far."""
        seen = []
        for name in self._map.values():
            if name not in seen:
                seen.append(name)
        return seen


def match_candidates(question: str, known_names: list[str]) -> list[str]:
    """
    Cheap, local (no LLM, no network, can't fail/hang) check for whether a
    question mentions one or more known candidate names.

    Matches on:
      - the full name appearing anywhere in the question (case-insensitive), or
      - any individual name part (first/last name, >2 characters) appearing
        as a whole word in the question -- so "what's Anirudh's CGPA?"
        matches "Anirudh Kulkarni" even without the full name typed out.

    Returns the list of matched known_names (original casing), in the order
    they were given. Empty list means "no person named -- don't scope
    retrieval by identity for this question."
    """
    if not known_names:
        return []

    q_lower = question.lower()
    matched = []

    for name in known_names:
        name_lower = name.lower()
        if name_lower in q_lower:
            matched.append(name)
            continue

        parts = [p for p in re.split(r"\s+", name_lower) if len(p) > 2]
        if any(re.search(rf"\b{re.escape(p)}\b", q_lower) for p in parts):
            matched.append(name)

    return matched


if __name__ == "__main__":
    # Quick manual test: python candidate_filter.py
    known = ["Anirudh Kulkarni", "Priya Sharma"]
    for q in [
        "What is Anirudh's CGPA?",
        "Compare Anirudh Kulkarni and Priya Sharma's projects",
        "What hackathons did Kulkarni win?",
        "What is the CGPA mentioned in the resume?",
    ]:
        print(f"{q!r:60s} -> {match_candidates(q, known)}")
