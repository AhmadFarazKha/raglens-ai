# RAGLens AI — Evaluate Your RAG Retrieval Before Wiring It to an LLM

Most RAG (retrieval-augmented generation) failures are retrieval failures. If the right passage never reaches the prompt, even a strong LLM cannot answer correctly — it guesses. RAGLens AI lets you measure that retrieval stage on its own, with labeled questions, **before** you spend tokens on generation.

It compares document-chunking configurations against a labeled question set and reports Recall@k, Precision@k, MRR, and hit rate, then recommends a configuration with the numbers to back it up.

**Honest scope:** the built-in retriever is a **TF-IDF lexical baseline implemented from scratch** — not an embedding model. It matches shared keywords, weighted by rarity. That is deliberate: it is a transparent yardstick. If an embedding retriever cannot beat this baseline on your labeled questions, your problem is probably chunking or data, not the model. An embedding backend plugs in behind the same `fit` / `search` interface (see Limitations).

![Measured metrics by chunking config](outputs/metrics_chart.png)

## Features

- **Sentence-aware chunking** — packs whole sentences up to a word budget, with configurable size and sentence-based overlap; document titles travel with every chunk.
- **TF-IDF index from scratch** — smoothed IDF, sublinear term frequency, L2-normalized sparse vectors, cosine search. No numpy, no sklearn.
- **Real evaluation metrics** — Recall@k, Precision@k, MRR (mean reciprocal rank), and hit rate@k at document level against gold document ids.
- **Chunking-config sweep** — evaluates several size/overlap combinations and recommends one (MRR first, then recall, precision, then smaller chunks for less prompt-token waste).
- **CLI** — `evaluate` one config, `sweep` several, or `search` chunks interactively.
- **Zero dependencies** — pure Python standard library (3.10+). Pillow + ffmpeg are only needed to regenerate the demo chart/video.

## Architecture

```mermaid
flowchart LR
    A[Corpus JSON<br/>id, title, text] --> B[Sentence-aware<br/>chunking<br/>size + overlap]
    B --> C[TF-IDF index<br/>from scratch]
    Q[Labeled questions<br/>gold doc ids] --> D[Cosine retrieval<br/>doc = best chunk]
    C --> D
    D --> E[Metrics<br/>Recall@k · Precision@k<br/>MRR · Hit@k]
    E --> F[Config sweep +<br/>recommendation<br/>JSON + Markdown report]
```

## Measured results (real run, bundled sample)

Bundled sample: **10 original documents** about AI engineering topics and **12 labeled questions** (mix of keyword and paraphrase phrasing, one question with two gold docs), k = 3. Reproduced by `python scripts/run_demo.py` and `python -m raglens sweep`:

| Config | Chunks | Avg chunk words | Recall@3 | Precision@3 | MRR | Hit@3 |
|---|---:|---:|---:|---:|---:|---:|
| small-60/10 | 30 | 40.6 | 1.000 | 0.361 | **0.917** | 1.000 |
| medium-120/20 | 15 | 83.3 | 1.000 | 0.361 | 0.833 | 1.000 |
| large-240/40 | 10 | 120.9 | 1.000 | 0.361 | **0.917** | 1.000 |

**Recommendation on this sample: `small-60/10`.** It ties the large config on MRR and recall, but its chunks average ~41 words instead of ~121, so each retrieved passage wastes far fewer prompt tokens. The medium config is the interesting failure: gold documents still land in the top 3 (Recall@3 = 1.000), but they rank lower (MRR 0.833) — exactly the kind of regression that is invisible without labeled evaluation.

Reading the numbers honestly:

- Precision@3 is capped at 0.333 for single-gold questions, so 0.361 means the gold doc is essentially always in the top 3.
- Recall@3 = 1.000 everywhere says this 10-document corpus is easy; the discriminating metric here is MRR. On a real corpus, expect recall to separate configs too.
- One paraphrase question ("stop a language model making up facts…") ranks its gold doc second in every config — a visible TF-IDF keyword-matching limit, and the first thing an embedding retriever should fix.

![Real CLI output](outputs/cli_output.png)

Demo video (labeled results walkthrough, generated from the real chart and numbers): `outputs/raglens_demo.mp4`. Full machine-readable report: `outputs/report.json`; human-readable: `outputs/report.md`.

## Setup

No installation or dependencies required. Clone and run with `PYTHONPATH=src`, or `pip install -e .` for the `raglens` console command.

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/raglens-ai.git
cd raglens-ai
$env:PYTHONPATH = "src"
python -m raglens sweep
python -m unittest discover -s tests -v
```

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/raglens-ai.git
cd raglens-ai
PYTHONPATH=src python3 -m raglens sweep
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Usage

```bash
# Compare chunking configs on the bundled sample
PYTHONPATH=src python3 -m raglens sweep

# Score one config, with per-question detail and a JSON report
PYTHONPATH=src python3 -m raglens evaluate --chunk-size 60 --overlap 10 --k 3 --verbose --out report.json

# Search chunks directly
PYTHONPATH=src python3 -m raglens search "how does HNSW speed up vector search" --k 3

# Regenerate chart, CLI capture, report and demo video (needs Pillow + ffmpeg)
python3 scripts/run_demo.py
```

### Use your own data

Corpus (`examples/corpus.json` format):

```json
[{"id": "my-doc", "title": "My Doc", "text": "Document body..."}]
```

Labeled questions (`examples/questions.json` format):

```json
[{"id": "q1", "question": "How does X work?", "gold_doc_ids": ["my-doc"]}]
```

Then point the CLI at your files: `python -m raglens sweep --corpus my_corpus.json --questions my_questions.json`. Write questions the way real users phrase them, including paraphrases — that is where retrievers actually differ.

### Library use

```python
from raglens import chunk_corpus, TfidfIndex, sweep_configs

report = sweep_configs(documents, questions, k=3)
print(report["recommended"], report["recommendation"])
```

## Project structure

```
raglens-ai/
├── src/raglens/
│   ├── chunking.py    # sentence-aware chunking with overlap
│   ├── index.py       # TF-IDF + cosine retrieval, from scratch
│   ├── evaluate.py    # Recall@k, Precision@k, MRR, hit rate, config sweep
│   └── cli.py         # evaluate / sweep / search commands
├── examples/          # 10-doc sample corpus + 12 labeled questions
├── scripts/run_demo.py
├── tests/test_raglens.py   # 17 stdlib unittest tests
└── outputs/           # report.json/md, metrics chart, CLI capture, demo video
```

## Limitations

- **TF-IDF is lexical.** Synonyms and paraphrases with no shared keywords will miss. It is a baseline to beat, not a production retriever. An embedding retriever plugs in by replacing `TfidfIndex` with a class exposing the same `fit(chunks)` / `search(query, k)` / `search_documents(query, k)` interface — the chunking, metrics, and sweep stay unchanged.
- **Tiny sample corpus.** 10 documents / 12 questions demonstrate the method; config rankings will not generalize. Evaluate on your own corpus with questions from real users.
- **Document-level metrics.** Gold labels are document ids and a document is scored by its best chunk; passage-level relevance (is the exact answering span retrieved?) is stricter and not measured yet.
- **Simple tokenizer/sentence splitter.** English-oriented, no stemming, abbreviations can split sentences oddly. Fine for a baseline; revisit for production text.
- **In-memory, single process.** No persistence, ANN index, or metadata filtering — those belong to the vector-database layer this tool helps you evaluate.

## Roadmap

- [ ] BM25 retriever alongside TF-IDF for a stronger lexical baseline
- [ ] Pluggable embedding backend (e.g. sentence-transformers / hosted embeddings) scored on the same labeled set
- [ ] Hybrid retrieval (lexical + embedding score fusion) and cross-encoder reranking evaluation
- [ ] Passage-level gold labels and nDCG
- [ ] Latency and index-size reporting per config, next to quality metrics

## Tests

17 stdlib `unittest` tests cover chunking size/overlap behavior, TF-IDF ranking, metric maths including MRR/recall edge cases, and an end-to-end sweep on the bundled sample:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE). Sample corpus and questions are original text written for this project.

## Author

**Ahmad Faraz Khan** — AI Engineer. Building practical AI tools in public: RAG/LLM evaluation, computer vision, and generative AI.
GitHub: [@AhmadFarazKha](https://github.com/AhmadFarazKha)
