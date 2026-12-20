"""
catalog.py
----------
A short "table of contents" for your document collection, so the router can
decide whether a question needs your documents WITHOUT searching them first.

For every PDF, ONE Groq call at ingest time writes a one-sentence summary and a
few topic keywords. The result is cached in chroma_db/catalog.json (next to
candidates.json), so it is never recomputed when the app restarts, and it is
wiped together with the vector store on "rebuild from scratch".

    HR_Leave_Policy.pdf (owner: Unknown, 6 pages)
      summary: Company leave policy: annual, sick, maternity leave and carry-forward rules.
      topics: annual leave, sick leave, maternity leave, holidays

Why this scales: the router sees one line per DOCUMENT, not chunks, and the
prompt is capped at config.ROUTER_CATALOG_MAX_DOCS documents. With more
documents than that, the router gets the most common topics across the whole
collection instead (see as_prompt_text). Retrieval itself only runs after the
router has chosen "rag".
"""

import json
import os
from collections import Counter

DESCRIBE_PROMPT = """Describe this document for a search router. Reply with ONLY a JSON object:
{"summary": "<one sentence: what kind of document it is and what it covers>",
 "topics": ["<3 to 8 short topic keywords a user might ask about>"]}

Document file name: {source}
First pages:
"""


class DocumentCatalog:
    """{source_filename: {"summary", "topics", "owner", "pages"}} persisted to a JSON file."""

    def __init__(self, path: str):
        self.path = path
        self._map: dict[str, dict] = {}
        self._load()

    # -------------------------------------------------------------- storage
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
            json.dump(self._map, f, indent=2, ensure_ascii=False)

    def reset(self) -> None:
        """Clear the catalog -- call this alongside vector_store.reset()."""
        self._map = {}
        if os.path.exists(self.path):
            try:
                os.remove(self.path)
            except OSError:
                pass

    # -------------------------------------------------------------- building
    def add(self, source: str, sample_text: str, groq_client, owner: str = "", pages: int = 0) -> dict:
        """Describes `source` with one Groq call the first time it is seen; reuses the cache after."""
        if source in self._map:
            entry = self._map[source]
            entry.update({"owner": owner or entry.get("owner", ""), "pages": max(pages, entry.get("pages", 0))})
            self._save()
            return entry
        described = self._describe_via_llm(source, sample_text, groq_client) or self._fallback(source, sample_text)
        entry = {**described, "owner": owner, "pages": pages}
        self._map[source] = entry
        self._save()
        return entry

    def _describe_via_llm(self, source: str, sample_text: str, groq_client) -> dict | None:
        try:
            from config import config
            response = groq_client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": "You summarise documents briefly and accurately."},
                    {"role": "user", "content": DESCRIBE_PROMPT.replace("{source}", source) + sample_text[:3000]},
                ],
                temperature=0.0,
                # reasoning model: keep its hidden reasoning short, or the JSON can come back empty
                max_tokens=400,
                extra_body={"reasoning_effort": "low", "include_reasoning": False},
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content or "{}")
        except Exception:
            return None
        summary = str(data.get("summary", "")).strip()
        topics = [str(t).strip() for t in data.get("topics", []) if str(t).strip()][:8]
        if not summary:
            return None
        return {"summary": summary[:300], "topics": topics}

    @staticmethod
    def _fallback(source: str, sample_text: str) -> dict:
        """No Groq: the file name plus the start of the text still tells the router a lot."""
        snippet = " ".join((sample_text or "").split())[:200]
        return {"summary": f"Document '{source}'. Starts with: {snippet}", "topics": []}

    # -------------------------------------------------------------- reading
    def entries(self) -> dict[str, dict]:
        return dict(self._map)

    def __len__(self) -> int:
        return len(self._map)

    def as_prompt_text(self, max_docs: int = 40) -> str:
        """What the router is shown. Empty string = no documents ingested."""
        if not self._map:
            return ""
        lines = []
        items = sorted(self._map.items())
        for source, e in items[:max_docs]:
            owner = e.get("owner") or ""
            who = f"owner: {owner}, " if owner and owner != "Unknown" else ""
            lines.append(f"- {source} ({who}{e.get('pages', '?')} pages): {e.get('summary', '')}"
                         + (f" Topics: {', '.join(e['topics'])}." if e.get("topics") else ""))
        if len(items) > max_docs:
            rest = items[max_docs:]
            topics = Counter(t.lower() for _, e in rest for t in e.get("topics", []))
            common = ", ".join(t for t, _ in topics.most_common(30))
            lines.append(f"- ...and {len(rest)} more documents. Their most common topics: {common or 'n/a'}.")
        return "\n".join(lines)
