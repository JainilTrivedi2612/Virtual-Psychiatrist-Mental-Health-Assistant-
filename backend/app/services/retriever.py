"""Semantic retrieval of similar past counselling sessions (the RAG context for the LLM)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .dataset import SessionRecord

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Match:
    record: SessionRecord
    score: float


class SessionRetriever:
    """Embeds every session once, then returns the top-k most similar for a query.

    Uses sentence-transformers (all-MiniLM-L6-v2) when available, otherwise a TF-IDF
    model so the app and tests can run without downloading torch models.
    """

    def __init__(self, records: list[SessionRecord], backend: str = "auto"):
        self.records = records
        self.backend = "tfidf"
        texts = [r.text for r in records]
        if backend in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                self._st = SentenceTransformer("all-MiniLM-L6-v2")
                self._matrix = self._st.encode(texts, normalize_embeddings=True)
                self.backend = "sentence-transformers"
            except Exception as exc:  # ImportError or model download failure
                if backend == "sentence-transformers":
                    raise
                log.info("sentence-transformers unavailable (%s); using TF-IDF retriever", exc)
        if self.backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self._matrix = self._tfidf.fit_transform(texts)

    def _embed(self, text: str):
        if self.backend == "sentence-transformers":
            return self._st.encode([text], normalize_embeddings=True)
        return self._tfidf.transform([text])

    def search(self, query: str, top_k: int = 5) -> list[Match]:
        if not query.strip() or not self.records:
            return []
        q = self._embed(query)
        if self.backend == "sentence-transformers":
            scores = (self._matrix @ q.T).ravel()
        else:
            scores = (self._matrix @ q.T).toarray().ravel()
        order = np.argsort(-scores)[:top_k]
        return [Match(self.records[i], float(scores[i])) for i in order]
