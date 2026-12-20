"""
hybrid.py
---------
Keyword search (BM25) and the fusion step for HYBRID retrieval.

Vector search (ChromaDB + bge embeddings) finds chunks with the same MEANING:
"how much time off do I get" finds the "Annual Leave: 24 days" chunk even though
no word matches. It is weaker at EXACT tokens: policy numbers (HR-POL-017),
names, codes, rare terms, numbers.

Keyword search (BM25) is the opposite: it scores chunks by the words they share
with the question, weighting rare words more. "HR-POL-017" or "Kavach" finds the
chunk that literally contains it.

Hybrid search runs both and merges the two ranked lists with Reciprocal Rank
Fusion (RRF):

    score(chunk) = sum over lists of  1 / (RRF_K + rank in that list)

RRF only uses ranks, so it never has to compare a cosine distance with a BM25
score (they are on different scales). A chunk near the top of BOTH lists wins;
a chunk that only one method found can still make the top results.

The BM25 index lives in memory and is built from the chunks already stored in
ChromaDB (one pass at startup, rebuilt after each ingest). Pure Python, no new
dependency to install. Comfortable up to tens of thousands of chunks; for
millions, use a search engine with built-in BM25 (Elasticsearch / OpenSearch).
"""

import math
import re
from collections import Counter, defaultdict

STOPWORDS = set("""a an and are as at be but by can do does for from has have how i if in is it its me my
of on or our so than that the their them then there these they this to us was we were what when where which
who why will with would you your""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers. Compound tokens like 'hr-pol-017' are kept whole AND
    split into parts, so both 'HR-POL-017' and 'POL 017' match."""
    tokens = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        parts = re.split(r"[-_/.]", tok)
        if len(parts) > 1:
            tokens.append(tok)
        tokens.extend(p for p in parts if p and p not in STOPWORDS)
    return tokens


def _matches(metadata: dict, where: dict | None) -> bool:
    """Supports the filters retrieve_smart uses: {"field": value} and {"field": {"$in": [...]}}."""
    if not where:
        return True
    for key, cond in where.items():
        value = (metadata or {}).get(key)
        if isinstance(cond, dict) and "$in" in cond:
            if value not in cond["$in"]:
                return False
        elif value != cond:
            return False
    return True


class BM25Index:
    """Okapi BM25 over stored chunks. k1/b are the standard defaults."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)  # token -> [(doc, tf)]
        self.avg_len = 0.0

    def __len__(self) -> int:
        return len(self.ids)

    def add(self, chunk_id: str, text: str, metadata: dict) -> None:
        idx = len(self.ids)
        tokens = tokenize(text)
        self.ids.append(chunk_id)
        self.texts.append(text)
        self.metas.append(metadata or {})
        self.lengths.append(len(tokens))
        for tok, tf in Counter(tokens).items():
            self.postings[tok].append((idx, tf))
        self.avg_len = sum(self.lengths) / len(self.lengths)

    def search(self, query: str, top_k: int = 20, where: dict | None = None) -> list[dict]:
        n = len(self.ids)
        if not n:
            return []
        scores: dict[int, float] = defaultdict(float)
        for tok in set(tokenize(query)):
            posting = self.postings.get(tok)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for idx, tf in posting:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[idx] / (self.avg_len or 1))
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(((s, i) for i, s in scores.items() if _matches(self.metas[i], where)), reverse=True)
        return [{"chunk_id": self.ids[i], "content": self.texts[i], "metadata": self.metas[i],
                 "bm25": round(s, 4), "distance": None} for s, i in ranked[:top_k]]


def reciprocal_rank_fusion(vector_hits: list[dict], keyword_hits: list[dict], top_k: int,
                           rrf_k: int = 60) -> list[dict]:
    """Merges two ranked hit lists. Each returned hit gets "found_by": "both" / "meaning" / "keyword"."""
    fused: dict[str, dict] = {}
    for label, hits in (("meaning", vector_hits), ("keyword", keyword_hits)):
        for rank, hit in enumerate(hits, start=1):
            entry = fused.setdefault(hit["chunk_id"], {**hit, "rrf": 0.0, "found_by": label})
            entry["rrf"] += 1.0 / (rrf_k + rank)
            if entry["found_by"] != label:
                entry["found_by"] = "both"
            if entry.get("distance") is None and hit.get("distance") is not None:
                entry["distance"] = hit["distance"]
    ranked = sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)
    return ranked[:top_k]
