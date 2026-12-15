"""Tests for RAGLens AI (stdlib unittest, no third-party runner needed).

Run from the repo root:
    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from raglens.chunking import chunk_corpus, chunk_document, split_sentences
from raglens.evaluate import (
    evaluate_config,
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    sweep_configs,
)
from raglens.index import TfidfIndex, tokenize

ROOT = Path(__file__).resolve().parents[1]


class TestChunking(unittest.TestCase):
    def test_split_sentences(self):
        self.assertEqual(
            split_sentences("One idea here. Another one follows! Really?"),
            ["One idea here.", "Another one follows!", "Really?"],
        )
        self.assertEqual(split_sentences("   "), [])

    def test_chunking_respects_size_and_keeps_sentences(self):
        text = " ".join(f"Sentence number {i} has five words." for i in range(20))
        chunks = chunk_document("doc", text, chunk_size=30, overlap=10)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.word_count, 30)
            self.assertTrue(chunk.text.endswith("."))
            self.assertEqual(chunk.doc_id, "doc")

    def test_chunking_overlap_repeats_trailing_sentence(self):
        text = ("Alpha bravo charlie delta echo. Foxtrot golf hotel india juliet. "
                "Kilo lima mike november oscar. Papa quebec romeo sierra tango.")
        chunks = chunk_document("doc", text, chunk_size=10, overlap=5)
        self.assertGreaterEqual(len(chunks), 2)
        # First sentence of chunk 2 must be the last sentence of chunk 1.
        self.assertEqual(
            split_sentences(chunks[1].text)[0],
            split_sentences(chunks[0].text)[-1],
        )

    def test_chunking_no_overlap_means_no_repeat(self):
        text = " ".join(f"Unique sentence {i} ends here." for i in range(10))
        chunks = chunk_document("doc", text, chunk_size=12, overlap=0)
        seen = [s for c in chunks for s in split_sentences(c.text)]
        self.assertEqual(len(seen), len(set(seen)))

    def test_chunking_rejects_bad_config(self):
        with self.assertRaises(ValueError):
            chunk_document("doc", "Some text here.", chunk_size=10, overlap=10)
        with self.assertRaises(ValueError):
            chunk_document("doc", "Some text here.", chunk_size=0, overlap=0)

    def test_chunk_ids_are_stable_and_unique(self):
        chunks = chunk_document("my-doc", "One. Two. Three. Four. Five. Six.",
                                chunk_size=2, overlap=0)
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(i.startswith("my-doc::chunk-") for i in ids))


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"id": "cats", "title": "Cats", "text": "Cats sleep all day and hunt mice at night."},
            {"id": "dogs", "title": "Dogs", "text": "Dogs bark at strangers and love long walks."},
            {"id": "fish", "title": "Fish", "text": "Fish swim in schools and breathe through gills."},
        ]
        self.index = TfidfIndex().fit(chunk_corpus(self.docs, chunk_size=50, overlap=0))

    def test_tokenize_lowercases_and_drops_stopwords(self):
        self.assertEqual(tokenize("The Cats, and the DOGS!"), ["cats", "dogs"])

    def test_tfidf_ranks_matching_doc_first(self):
        ranked = self.index.search_documents("which animal hunts mice at night", k=3)
        self.assertEqual(ranked[0][0], "cats")
        self.assertGreater(ranked[0][1], 0)

    def test_rare_term_beats_common_term(self):
        # "gills" appears in one doc only, so it should dominate ranking.
        ranked = self.index.search_documents("gills", k=3)
        self.assertEqual(ranked[0][0], "fish")

    def test_no_shared_keywords_returns_empty(self):
        self.assertEqual(self.index.search("quantum entanglement photon", k=3), [])

    def test_search_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            self.index.search("cats", k=0)


class TestMetrics(unittest.TestCase):
    def test_recall_precision_hit(self):
        ranked = ["a", "b", "c", "d"]
        gold = {"b", "d"}
        self.assertAlmostEqual(recall_at_k(ranked, gold, 3), 0.5)
        self.assertAlmostEqual(recall_at_k(ranked, gold, 4), 1.0)
        self.assertAlmostEqual(precision_at_k(ranked, gold, 4), 0.5)
        self.assertEqual(hit_at_k(ranked, gold, 1), 0.0)
        self.assertEqual(hit_at_k(ranked, gold, 2), 1.0)

    def test_reciprocal_rank_positions(self):
        self.assertEqual(reciprocal_rank(["a", "b"], {"a"}), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["a", "b", "c"], {"c"}), 1 / 3)
        self.assertEqual(reciprocal_rank(["a", "b"], {"z"}), 0.0)

    def test_metric_edge_cases(self):
        self.assertEqual(recall_at_k([], {"a"}, 3), 0.0)
        self.assertEqual(recall_at_k(["a"], set(), 3), 0.0)
        self.assertEqual(precision_at_k(["a"], {"a"}, 0), 0.0)
        self.assertEqual(reciprocal_rank([], {"a"}), 0.0)


class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.documents = json.loads((ROOT / "examples" / "corpus.json").read_text())
        self.questions = json.loads((ROOT / "examples" / "questions.json").read_text())

    def test_bundled_sample_shape(self):
        self.assertEqual(len(self.documents), 10)
        self.assertEqual(len(self.questions), 12)
        doc_ids = {d["id"] for d in self.documents}
        for q in self.questions:
            self.assertTrue(set(q["gold_doc_ids"]) <= doc_ids)

    def test_sweep_produces_valid_metrics_and_recommendation(self):
        report = sweep_configs(self.documents, self.questions, k=3)
        self.assertEqual(len(report["configs"]), 3)
        self.assertIn(report["recommended"],
                      [c["name"] for c in report["configs"]])
        for config in report["configs"]:
            for value in config["metrics"].values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)
            self.assertEqual(len(config["per_question"]), 12)

    def test_smaller_chunks_make_more_chunks(self):
        small = evaluate_config(self.documents, self.questions, 60, 10, k=3)
        large = evaluate_config(self.documents, self.questions, 240, 40, k=3)
        self.assertGreater(small["num_chunks"], large["num_chunks"])


if __name__ == "__main__":
    unittest.main()
