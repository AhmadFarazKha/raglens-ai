"""Command-line interface: evaluate, sweep, and search."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .chunking import chunk_corpus
from .evaluate import DEFAULT_CONFIGS, evaluate_config, sweep_configs
from .index import TfidfIndex


def _load_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _print_result(result: dict) -> None:
    m = result["metrics"]
    k = result["k"]
    print(
        f"{result['name']:<16} chunks={result['num_chunks']:<4} "
        f"Recall@{k}={m['recall_at_k']:.3f}  Precision@{k}={m['precision_at_k']:.3f}  "
        f"MRR={m['mrr']:.3f}  Hit@{k}={m['hit_rate_at_k']:.3f}"
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    documents = _load_json(args.corpus)
    questions = _load_json(args.questions)
    result = evaluate_config(
        documents, questions,
        chunk_size=args.chunk_size, overlap=args.overlap, k=args.k,
    )
    print(f"Documents: {result['num_documents']}  Questions: {result['num_questions']}")
    _print_result(result)
    if args.verbose:
        for row in result["per_question"]:
            print(f"  {row['question_id']}: gold={row['gold_doc_ids']} "
                  f"ranked={row['ranked_doc_ids'][:args.k]} "
                  f"RR={row['reciprocal_rank']:.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    documents = _load_json(args.corpus)
    questions = _load_json(args.questions)
    report = sweep_configs(documents, questions, k=args.k)
    print(f"RAGLens sweep: {report['num_documents']} documents, "
          f"{report['num_questions']} labeled questions, k={report['k']}")
    print("-" * 88)
    for result in report["configs"]:
        _print_result(result)
    print("-" * 88)
    print(f"Recommended: {report['recommended']}")
    print(report["recommendation"])
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    documents = _load_json(args.corpus)
    chunks = chunk_corpus(documents, chunk_size=args.chunk_size, overlap=args.overlap)
    index = TfidfIndex().fit(chunks)
    hits = index.search(args.query, k=args.k)
    if not hits:
        print("No matching chunks (TF-IDF needs shared keywords).")
        return 0
    for rank, hit in enumerate(hits, start=1):
        preview = hit.chunk.text[:160].replace("\n", " ")
        print(f"{rank}. [{hit.score:.3f}] {hit.chunk.chunk_id}: {preview}...")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raglens",
        description="Evaluate a RAG retrieval pipeline (TF-IDF baseline) "
                    "before wiring it to an LLM.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Score one chunking config")
    p_eval.add_argument("--corpus", default="examples/corpus.json")
    p_eval.add_argument("--questions", default="examples/questions.json")
    p_eval.add_argument("--chunk-size", type=int, default=120)
    p_eval.add_argument("--overlap", type=int, default=20)
    p_eval.add_argument("--k", type=int, default=3)
    p_eval.add_argument("--out", default=None, help="Write JSON result here")
    p_eval.add_argument("--verbose", action="store_true")
    p_eval.set_defaults(func=cmd_evaluate)

    p_sweep = sub.add_parser("sweep", help="Compare chunking configs")
    p_sweep.add_argument("--corpus", default="examples/corpus.json")
    p_sweep.add_argument("--questions", default="examples/questions.json")
    p_sweep.add_argument("--k", type=int, default=3)
    p_sweep.add_argument("--out", default=None, help="Write JSON report here")
    p_sweep.set_defaults(func=cmd_sweep)

    p_search = sub.add_parser("search", help="Search chunks for a query")
    p_search.add_argument("query")
    p_search.add_argument("--corpus", default="examples/corpus.json")
    p_search.add_argument("--chunk-size", type=int, default=120)
    p_search.add_argument("--overlap", type=int, default=20)
    p_search.add_argument("--k", type=int, default=5)
    p_search.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
