"""Sentence-aware document chunking.

Chunks are built by packing whole sentences until a word budget is
reached, then carrying a small sentence-based overlap into the next
chunk. Keeping sentences intact avoids cutting an idea in half, which
matters when a chunk is later shown to an LLM as retrieved context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences (simple, dependency-free)."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    return [s.strip() for s in _SENTENCE_RE.findall(cleaned) if s.strip()]


def _word_count(sentence: str) -> int:
    return len(sentence.split())


def chunk_document(
    doc_id: str,
    text: str,
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[Chunk]:
    """Chunk one document.

    Args:
        doc_id: Stable identifier of the source document.
        text: Document body.
        chunk_size: Maximum words per chunk (a single sentence longer
            than this is kept whole rather than cut mid-sentence).
        overlap: Approximate words of trailing sentences repeated at
            the start of the next chunk. Must be < chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = split_sentences(text)
    if not sentences:
        return []

    groups: list[list[str]] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        words = _word_count(sentence)
        if current and current_words + words > chunk_size:
            groups.append(current)
            # Carry trailing sentences worth up to `overlap` words.
            carry: list[str] = []
            carry_words = 0
            for prev in reversed(current):
                prev_words = _word_count(prev)
                if carry and carry_words + prev_words > overlap:
                    break
                if not carry and prev_words > overlap:
                    break
                carry.insert(0, prev)
                carry_words += prev_words
            current = carry
            current_words = carry_words
            # If overlap + new sentence still overflows, drop carry.
            if current and current_words + words > chunk_size:
                current = []
                current_words = 0
        current.append(sentence)
        current_words += words

    if current:
        groups.append(current)

    return [
        Chunk(
            chunk_id=f"{doc_id}::chunk-{i}",
            doc_id=doc_id,
            text=" ".join(group),
            index=i,
        )
        for i, group in enumerate(groups)
    ]


def chunk_corpus(
    documents: list[dict],
    chunk_size: int = 120,
    overlap: int = 20,
) -> list[Chunk]:
    """Chunk every document in a corpus of {id, title, text} dicts.

    The title is prepended to the body so title keywords are searchable,
    mirroring a common production RAG practice.
    """
    chunks: list[Chunk] = []
    for doc in documents:
        body = f"{doc.get('title', '')}. {doc['text']}".strip()
        chunks.extend(chunk_document(doc["id"], body, chunk_size, overlap))
    return chunks
