"""TF-IDF indexing and cosine retrieval, implemented from scratch.

This is deliberately a transparent lexical baseline, NOT an embedding
model: it matches shared words, weighted by how rare they are in the
corpus. That makes it a good, honest yardstick — if an embedding
retriever cannot beat this baseline on your labeled questions, the
problem is probably chunking or data, not the model. An embedding
backend would plug in by replacing TfidfIndex with a class exposing
the same ``fit`` / ``search`` interface.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    "a an the and or of to in on for with is are be by as at from that this "
    "it its into can how what why when which who do does you your we our "
    "they their them then than so such if but not no yes".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with a small stopword list removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


class TfidfIndex:
    """Sparse TF-IDF vectors (dicts) with cosine-similarity search."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.idf: dict[str, float] = {}
        self.vectors: list[dict[str, float]] = []

    def fit(self, chunks: list[Chunk]) -> "TfidfIndex":
        self.chunks = list(chunks)
        n = len(self.chunks)
        doc_freq: Counter[str] = Counter()
        term_counts: list[Counter[str]] = []
        for chunk in self.chunks:
            counts = Counter(tokenize(chunk.text))
            term_counts.append(counts)
            doc_freq.update(counts.keys())
        # Smoothed IDF: rare terms weigh more; +1 keeps weights positive.
        self.idf = {
            term: math.log((1 + n) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self.vectors = [self._vectorize_counts(c) for c in term_counts]
        return self

    def _vectorize_counts(self, counts: Counter[str]) -> dict[str, float]:
        vec = {
            term: (1.0 + math.log(count)) * self.idf.get(term, 0.0)
            for term, count in counts.items()
            if term in self.idf
        }
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0:
            return {}
        return {term: v / norm for term, v in vec.items()}

    def vectorize(self, text: str) -> dict[str, float]:
        return self._vectorize_counts(Counter(tokenize(text)))

    def search(self, query: str, k: int = 5) -> list[ScoredChunk]:
        """Return the top-k chunks by cosine similarity (score > 0)."""
        if k <= 0:
            raise ValueError("k must be positive")
        qvec = self.vectorize(query)
        if not qvec:
            return []
        scored: list[ScoredChunk] = []
        for chunk, vec in zip(self.chunks, self.vectors):
            # Iterate over the smaller side of the sparse dot product.
            if len(qvec) <= len(vec):
                score = sum(w * vec.get(t, 0.0) for t, w in qvec.items())
            else:
                score = sum(w * qvec.get(t, 0.0) for t, w in vec.items())
            if score > 0:
                scored.append(ScoredChunk(chunk=chunk, score=score))
        scored.sort(key=lambda s: (-s.score, s.chunk.chunk_id))
        return scored[:k]

    def search_documents(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Document-level ranking: each doc scored by its best chunk.

        Returns [(doc_id, best_chunk_score), ...] in rank order. This is
        the ranking the evaluation metrics are computed against, since
        gold labels are document ids.
        """
        best: dict[str, float] = {}
        for hit in self.search(query, k=max(k * 10, len(self.chunks) or 1)):
            doc_id = hit.chunk.doc_id
            if hit.score > best.get(doc_id, 0.0):
                best[doc_id] = hit.score
        ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
