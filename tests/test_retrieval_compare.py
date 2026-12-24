"""Run without loading the model stack or importing pytest fixtures."""

import io
import json
import math
import unittest
from contextlib import redirect_stdout, redirect_stderr
from itertools import product
from pathlib import Path
from unittest.mock import patch

from src.evaluation.compare import compare, main, read_pairs, render
from src.evaluation.metrics import RetrievalMetrics as Metrics
from src.retrieval.sparse.bm25_retriever import BM25Retriever


DEMO = Path(__file__).resolve().parents[1] / "examples" / "retrieval_changes.jsonl"


def pair(old, new, gold=("x",)):
    return {"id": "case", "relevant": list(gold), "before": old, "after": new}


class RetrievalDiffTests(unittest.TestCase):
    def test_aggregate_hides_a_regression(self):
        with DEMO.open() as fh:
            report = compare(read_pairs(fh))
        self.assertEqual(report["means"]["before"], report["means"]["after"])
        self.assertEqual(report["regressions"], 1)
        self.assertEqual(report["cases"][0]["lost"], ["refund-v3"])
        self.assertIn("DOWN  refund-window", render(report))

    def test_no_credit_beyond_cutoff(self):
        report = compare([pair(["x"], ["z", "x"])], k=1)
        self.assertEqual(report["means"]["after"], {"rr": 0, "recall": 0, "ndcg": 0})

    def test_rank_drop_matters_even_if_recall_is_flat(self):
        report = compare([pair(["x"], ["y", "x"])], k=2)
        self.assertEqual(report["means"]["after"]["recall"], 1)
        self.assertEqual(report["means"]["after"]["rr"], 0.5)
        self.assertAlmostEqual(report["means"]["after"]["ndcg"], 1 / math.log2(3))
        self.assertEqual(report["regressions"], 1)

    def test_mixed_change_is_flagged(self):
        report = compare([pair(["x"], ["z", "x", "y"], ("x", "y"))])
        self.assertEqual(report["cases"][0]["status"], "mixed")
        self.assertEqual(report["regressions"], 1)

    def test_document_swap_preserves_evidence_of_lost_ids(self):
        report = compare([pair(["x"], ["y"], ("x", "y"))])
        self.assertEqual(report["regressions"], 0)
        self.assertIn("lost x | gained y", render(report))

    def test_duplicate_hits_take_positions_and_do_not_earn_extra_credit(self):
        self.assertEqual(Metrics.recall_at_k(["x", "x"], ["x"], 1), 1)
        self.assertEqual(Metrics.ndcg_at_k(["x"], ["x", "x"], 2), 1)
        self.assertLess(Metrics.ndcg_at_k(["x", "y"], ["x", "x", "y"], 3), 1)
        self.assertEqual(Metrics.recall_at_k(["x", "y"], ["x", "x", "y"], 2), 0.5)

    def test_exhaustive_small_rankings_stay_in_range(self):
        for n in range(5):
            for order in product("xyz", repeat=n):
                for k in (1, 2, 3):
                    score = Metrics.ndcg_at_k(["x", "y"], list(order), k)
                    self.assertTrue(0 <= score <= 1)

    def test_invalid_inputs_never_look_like_a_pass(self):
        valid = pair([], [])
        for rows in ([], [None], [{}], [valid, valid], [dict(valid, relevant=[])],
                     [dict(valid, before="doc")], [dict(valid, after=[None])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                compare(rows)
        for k in (0, -1, 0.8, True):
            with self.assertRaises(ValueError):
                compare([valid], k)
        with self.assertRaisesRegex(ValueError, "line 2"):
            list(read_pairs(['\n', '{"id":1,"id":2}']))

    def test_gate_and_json(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main([str(DEMO), "--json", "--fail-on-regression"])
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(output.getvalue())["queries"], 4)

    def test_stdin_clean_run_and_malformed_line(self):
        with patch("sys.stdin", io.StringIO(json.dumps(pair([], ["x"])))), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["-", "--fail-on-regression"]), 0)
        with patch("sys.stdin", io.StringIO("{")), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                main(["-"])
            self.assertEqual(exc.exception.code, 2)


class BM25ComparisonTests(unittest.TestCase):
    def test_token_filter_regression(self):
        def search(min_length):
            index = BM25Retriever({"min_token_length": min_length})
            index.add_documents([
                {"id": "global", "text": "Refund policy"},
                {"id": "eu", "text": "EU refund policy"},
            ])
            return [item["id"] for item in index.search("EU refund")]
        report = compare([pair(search(2), search(3), ("eu",))], k=1)
        self.assertEqual(report["cases"][0]["lost"], ["eu"])

    def test_reindex_matches_a_fresh_index(self):
        index = BM25Retriever({})
        index.add_documents([{"id": "a", "text": "obsolete policy"}])
        new = [{"id": "a", "text": "policy policy"}, {"id": "b", "text": "shipping"}]
        index.add_documents(new)
        index.add_documents(new)
        fresh = BM25Retriever({})
        fresh.add_documents(new)
        self.assertEqual(index.doc_freqs, fresh.doc_freqs)
        self.assertEqual(index.all_tokens, fresh.all_tokens)
        self.assertEqual(index.search("policy"), fresh.search("policy"))
        index.delete_documents(["a"])
        self.assertEqual(index.all_tokens, {"shipping"})

    def test_no_indexable_tokens(self):
        index = BM25Retriever({})
        index.add_documents([{"id": "a", "text": "the and a"}])
        self.assertEqual(index.search("policy"), [])


if __name__ == "__main__":
    unittest.main()
