import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

from insurance_trends.services.insurance_rules.taxonomy import INSURANCE_TAXONOMY
from insurance_trends.utils.text_match import matched_terms

# Words that appear in almost every insurance post and do not help separate topics
INSURANCE_STOPWORDS = {
    "insurance", "insurer", "insurers", "insured", "policyholder",
    "policyholders", "company", "companies", "customer", "customers"
}

ALL_STOPWORDS = list(ENGLISH_STOP_WORDS.union(INSURANCE_STOPWORDS))

# How strongly the taxonomy keyword features pull posts together (0 = plain TF-IDF)
KEYWORD_WEIGHT = 1.0

# "tfidf" (default, tested) or "minilm" (sentence-transformers all-MiniLM-L6-v2;
# optional: pip install -r requirements-ml.txt). Falls back to tfidf if unavailable.
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "tfidf").lower()
MINILM_MODEL = "all-MiniLM-L6-v2"
_minilm_model = None


def _load_minilm():
    global _minilm_model
    if _minilm_model is None:
        from sentence_transformers import SentenceTransformer
        _minilm_model = SentenceTransformer(MINILM_MODEL)
    return _minilm_model


class EmbeddingService:
    """Domain-guided embeddings: TF-IDF vectors + one normalised feature per
    taxonomy category. Plain TF-IDF on short posts gives mixed clusters."""

    def __init__(self, keyword_weight=KEYWORD_WEIGHT, backend=None):

        self.keyword_weight = keyword_weight
        self.backend = (backend or EMBEDDING_BACKEND).lower()
        self.backend_used = "tfidf"
        self.vectorizer = TfidfVectorizer(
            stop_words=ALL_STOPWORDS,
            ngram_range=(1, 2),
            max_df=0.6,
            min_df=1,
            token_pattern=r"\b[a-zA-Z][a-zA-Z0-9-]{2,}\b",
            lowercase=True,
            sublinear_tf=True
        )

    def keyword_features(self, texts):
        feats = np.array([
            [len(matched_terms(t, kws)) for kws in INSURANCE_TAXONOMY.values()]
            for t in texts
        ], dtype=float)
        norms = np.linalg.norm(feats, axis=1, keepdims=True)
        return np.divide(feats, norms, out=np.zeros_like(feats), where=norms > 0)

    def _text_vectors(self, texts):
        if self.backend == "minilm":
            try:
                vectors = _load_minilm().encode(texts, normalize_embeddings=True)
                self.backend_used = "minilm"
                return np.asarray(vectors)
            except Exception as exc:  # package missing or model download blocked
                print(f"[embeddings] MiniLM unavailable, using TF-IDF: {exc}")
        self.backend_used = "tfidf"
        return self.vectorizer.fit_transform(texts).toarray()

    def generate_embeddings(self, texts):
        vectors = self._text_vectors(texts)
        if self.keyword_weight == 0:
            return vectors
        return np.hstack([vectors, self.keyword_weight * self.keyword_features(texts)])
