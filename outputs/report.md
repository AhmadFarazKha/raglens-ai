# RAGLens AI — chunking sweep report

Corpus: 10 documents | Labeled questions: 12 | k = 3 | Retriever: TF-IDF baseline (lexical, not embeddings)

| Config | Chunks | Avg chunk words | Recall@3 | Precision@3 | MRR | Hit@3 |
|---|---:|---:|---:|---:|---:|---:|
| small-60/10 | 30 | 40.6 | 1.000 | 0.361 | 0.917 | 1.000 |
| medium-120/20 | 15 | 83.3 | 1.000 | 0.361 | 0.833 | 1.000 |
| large-240/40 | 10 | 120.9 | 1.000 | 0.361 | 0.917 | 1.000 |

**Recommended: small-60/10**

Use 'small-60/10' (chunk_size=60 words, overlap=10): highest MRR (0.917) with Recall@3 1.000 on this labeled set, using 30 chunks. Re-check on your own corpus and questions before production use.

Note: Precision@3 is capped at 0.333 for single-gold questions, so ~0.36 here means the gold document is essentially always in the top 3. This is a 10-document sample corpus: treat the ranking of configs as a method demo, not a universal rule.
