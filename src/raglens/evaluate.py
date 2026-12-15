"""Retrieval evaluation metrics and chunking-configuration sweep.

Metrics are computed at document level against labeled questions, each
with one or more gold document ids:

- Recall@k:    fraction of gold docs found in the top k.
- Precision@k: fraction of the top k that are gold docs.
- MRR:         mean reciprocal rank of the first gold doc.
- Hit rate@k:  fraction of questions with >= 1 gold doc in the top k.
"""
from __future__ import annotations

from .chunking import chunk_corpus
from .index import TfidfIndex

DEFAULT_CONFIGS = [
    {"name": "small-60/10", "chunk_size": 60, "overlap": 10},
    {"name": "medium-120/20", "chunk_size": 120, "overlap": 20},
    {"name": "large-240/40", "chunk_size": 240, "overlap": 40},
]


def recall_at_k(ranked_doc_ids: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked_doc_ids[:k]) & gold) / len(gold)


def precision_at_k(ranked_doc_ids: list[str], gold: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(ranked_doc_ids[:k]) & gold) / k


def reciprocal_rank(ranked_doc_ids: list[str], gold: set[str]) -> float:
    for i, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in gold:
            return 1.0 / i
    return 0.0


def hit_at_k(ranked_doc_ids: list[str], gold: set[str], k: int) -> float:
    return 1.0 if set(ranked_doc_ids[:k]) & gold else 0.0


def evaluate_config(
    documents: list[dict],
    questions: list[dict],
    chunk_size: int,
    overlap: int,
    k: int = 3,
    name: str | None = None,
) -> dict:
    """Build an index for one chunking config and score every question."""
    chunks = chunk_corpus(documents, chunk_size=chunk_size, overlap=overlap)
    index = TfidfIndex().fit(chunks)
    # Rank deeper than k so MRR sees the first gold doc even below k.
    depth = max(k, len(documents))

    per_question = []
    totals = {"recall_at_k": 0.0, "precision_at_k": 0.0, "mrr": 0.0, "hit_rate_at_k": 0.0}
    for q in questions:
        gold = set(q["gold_doc_ids"])
        ranked = [doc_id for doc_id, _ in index.search_documents(q["question"], k=depth)]
        row = {
            "question_id": q["id"],
            "question": q["question"],
            "gold_doc_ids": sorted(gold),
            "ranked_doc_ids": ranked,
            "recall_at_k": recall_at_k(ranked, gold, k),
            "precision_at_k": precision_at_k(ranked, gold, k),
            "reciprocal_rank": reciprocal_rank(ranked, gold),
            "hit_at_k": hit_at_k(ranked, gold, k),
        }
        per_question.append(row)
        totals["recall_at_k"] += row["recall_at_k"]
        totals["precision_at_k"] += row["precision_at_k"]
        totals["mrr"] += row["reciprocal_rank"]
        totals["hit_rate_at_k"] += row["hit_at_k"]

    n = len(questions) or 1
    metrics = {key: round(value / n, 4) for key, value in totals.items()}
    return {
        "name": name or f"chunk-{chunk_size}/overlap-{overlap}",
        "chunk_size": chunk_size,
        "overlap": overlap,
        "k": k,
        "num_documents": len(documents),
        "num_chunks": len(chunks),
        "avg_chunk_words": round(
            sum(c.word_count for c in chunks) / len(chunks), 1
        ) if chunks else 0.0,
        "num_questions": len(questions),
        "metrics": metrics,
        "per_question": per_question,
    }


def sweep_configs(
    documents: list[dict],
    questions: list[dict],
    configs: list[dict] | None = None,
    k: int = 3,
) -> dict:
    """Evaluate several chunking configs and recommend the best one.

    Ranking key: MRR first (is the right doc at the top?), then
    Recall@k, then Precision@k, then smaller average chunks (equal
    quality with less prompt-token waste per retrieved passage).
    """
    configs = configs or DEFAULT_CONFIGS
    results = [
        evaluate_config(
            documents, questions,
            chunk_size=c["chunk_size"], overlap=c["overlap"],
            k=k, name=c.get("name"),
        )
        for c in configs
    ]
    ranked = sorted(
        results,
        key=lambda r: (
            -r["metrics"]["mrr"],
            -r["metrics"]["recall_at_k"],
            -r["metrics"]["precision_at_k"],
            r["avg_chunk_words"],
        ),
    )
    best = ranked[0]
    return {
        "k": k,
        "num_documents": len(documents),
        "num_questions": len(questions),
        "configs": results,
        "recommended": best["name"],
        "recommendation": (
            f"Use '{best['name']}' (chunk_size={best['chunk_size']} words, "
            f"overlap={best['overlap']}): highest MRR "
            f"({best['metrics']['mrr']:.3f}) with Recall@{k} "
            f"{best['metrics']['recall_at_k']:.3f} on this labeled set, "
            f"using {best['num_chunks']} chunks. Re-check on your own "
            f"corpus and questions before production use."
        ),
    }
