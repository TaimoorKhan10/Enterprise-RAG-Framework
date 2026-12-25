from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from .inputs import judgments, paired, ranking
from .__main__ import main
from .report import html
from src.evaluation.compare import compare


class InputTests(unittest.TestCase):
    def test_two_judgment_layouts(self):
        expected = {"alpha": {"new"}}
        self.assertEqual(judgments(["alpha 0 old 0", "alpha 0 new 2"]), expected)
        self.assertEqual(judgments(["query-id\tcorpus-id\tscore", "alpha old -1", "alpha new 1"]), expected)

    def test_broken_judgments(self):
        for rows in ([], ["a 0 x 0"], ["a 0 x 1", "a 0 x 2"], ["a 0 NaN 1.0e+"],
                     ["q 0 d Inf"], ["q d 1"], ["q 0 d 0.0", "a 0 b 2"]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                judgments(rows)

    def test_score_order_and_equal_scores(self):
        rows = ["q Q0 z 1 1.000 demo", "q Q0 b 3 2 demo", "q Q0 a 2 1 demo"]
        for seq in (rows, rows[::-1]):
            self.assertEqual(ranking(seq, {"q": {"a"}}), {"q": ["b","a","z"]})

    def test_bad_runs(self):
        row = "q Q0 a 0 1 demo"
        for rows in ([], [row,row], [row,"q Q0 b 2 1 other"], ["q Q0 a 1 NaN tag"],
                     ["z Q0 a 1 2 demo"], ["q Q0 b -1 2 demo"], ["q a 1"]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ranking(rows, {"q":{"a"}})

    def test_missing_query_is_a_miss(self):
        rows = paired({"a":{"x"}, "b":{"y"}}, {"a":["x"],"b":["y"]}, {"b":["y"]})
        result = compare(rows)
        self.assertEqual(result["means"]["after"]["recall"], .5)
        self.assertEqual(result["regressions"], 1)

    def test_markup_is_escaped(self):
        row = {"id":"<script>", "relevant":["a&b"], "before":["a&b"], "after":[]}
        result = compare([row])
        result["missing"] = {"before":0, "after":1}
        page = html(result)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("a&amp;b", page)
        self.assertNotIn("<script>", page)
        self.assertNotIn("http://", page)


class CommandTests(unittest.TestCase):
    def invoke(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = main(list(map(str, args)))
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()

    def test_demo_masks_regression(self):
        code, raw, _ = self.invoke("--demo", "--json", "--fail-on-regression")
        result = json.loads(raw)
        self.assertEqual(code, 1)
        self.assertEqual(result["means"]["before"], result["means"]["after"])
        self.assertEqual(result["regressions"], 1)
        swap = next(row for row in result["cases"] if row["id"] == "pagination")
        self.assertEqual((swap["status"],swap["lost"]),("flat",["offset-guide"]))

    def test_demo_cutoff(self):
        code, raw, _ = self.invoke("--demo", "--json", "--k", 4)
        self.assertEqual(code, 0)
        result = json.loads(raw)
        self.assertEqual(result["means"]["after"]["recall"], .875)
        self.assertEqual(result["regressions"], 1)

    def test_html_created_once(self):
        with tempfile.TemporaryDirectory() as d:
            page = Path(d) / "result.html"
            self.assertEqual(self.invoke("--demo", "--html", page)[0], 0)
            self.assertIn("swap",page.read_text(encoding="utf-8"))
            page.write_text("keep")
            self.assertEqual(self.invoke("--demo", "--html", page)[0], 2)
            self.assertEqual(page.read_text(), "keep")

    def test_missing_query_modes(self):
        with tempfile.TemporaryDirectory() as d:
            qrels, run = Path(d)/"qrels", Path(d)/"run"
            qrels.write_text("a 0 x 1\nb 0 y 1")
            run.write_text("a Q0 x 1 0.4 m")
            code, raw, err = self.invoke(qrels, run, run, "--json")
            self.assertEqual(code,0)
            self.assertIn("misses",err)
            self.assertEqual(json.loads(raw)["missing"],{"before":1,"after":1})
            self.assertEqual(self.invoke(qrels, run, run, "--require-complete")[0],2)

    def test_invalid_usage(self):
        for args in ([], ["--demo","path"], ["--k","0","--demo"], ["unknown"]):
            self.assertEqual(self.invoke(*args)[0], 2)

    def test_flat_swap_and_selective_gate(self):
        with tempfile.TemporaryDirectory() as d:
            qrels, old, new, required = [Path(d) / name for name in ("qrels", "old", "new", "required")]
            qrels.write_text("q 0 a 1\nq 0 b 1\nq 0 c 0")
            old.write_text("q Q0 a 1 10 old")
            new.write_text("q Q0 b 1 10 new\nq Q0 a 2 7 new")
            args = (qrels, old, new, "--k", 1)
            self.assertEqual(self.invoke(*args, "--fail-on-regression")[0], 0)
            self.assertEqual(self.invoke(*args, "--fail-on-loss")[0], 1)
            required.write_text("q b")
            self.assertEqual(self.invoke(*args, "--require-evidence", required)[0], 0)
            required.write_text("q a")
            code, raw, _ = self.invoke(*args, "--require-evidence", required, "--json")
            self.assertEqual(code, 1)
            result = json.loads(raw)
            self.assertEqual(result["lost_pairs"], 1)
            self.assertEqual(result["cases"][0]["missing_required"], ["a"])
            self.assertEqual(self.invoke(qrels, old, new, "--k", 2, "--require-evidence", required,
                                         "--fail-on-loss")[0], 0)
            for invalid in ("", "q", "q a 1", "q a\nq a", "z a", "q c", "q unknown"):
                required.write_text(invalid)
                self.assertEqual(self.invoke(*args, "--require-evidence", required)[0], 2)

    def test_evidence_missing_from_both_runs(self):
        with tempfile.TemporaryDirectory() as d:
            qrels, run, required, page = [Path(d) / name for name in ("qrels", "run", "required", "r.html")]
            qrels.write_text("q 0 <doc> 1\na 0 x 1")
            run.write_text("a Q0 x 1 1 run")
            required.write_text("q <doc>")
            code, out, _ = self.invoke(qrels, run, run, "--html", page, "--require-evidence", required)
            self.assertEqual(code, 1)
            self.assertIn("q  missing <doc>", out)
            self.assertIn("&lt;doc&gt;", page.read_text(encoding="utf-8"))
            self.assertNotIn("<doc>", page.read_text(encoding="utf-8"))
