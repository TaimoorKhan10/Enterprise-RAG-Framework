"""Exercise the same isolated interpreter invocation used by the composite action."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ActionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "test workspace"
        self.root.mkdir()
        (self.root / "qrels").write_text("q 0 canary 1\nq 0 new 1")
        (self.root / "before").write_text("q Q0 canary 1 1 v1")
        (self.root / "after").write_text("q Q0 new 1 1 v2")
        (self.root / "required").write_text("q canary")
        (self.root / "rankshift.py").write_text("raise RuntimeError('shadowed')")
        self.env = dict(GITHUB_WORKSPACE=str(self.root), GITHUB_OUTPUT=str(self.root / "outputs"),
                        GITHUB_STEP_SUMMARY=str(self.root / "summary"), RS_QRELS="qrels",
                        RS_BASELINE="before", RS_CANDIDATE="after", RS_POLICY="regression",
                        RS_COMPLETE="true", RS_K="1")

    def run_action(self, expected, **changes):
        env = {**self.env, **changes}
        outputs = Path(env["GITHUB_OUTPUT"])
        summary = Path(env["GITHUB_STEP_SUMMARY"])
        outputs.write_text("")
        summary.write_text("")
        command = [sys.executable, "-I", "-S", str(Path(__file__).resolve().with_name("action.py"))]
        proc = subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, expected, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertNotIn("canary", proc.stdout + outputs.read_text() + summary.read_text(encoding="utf-8"))
        if expected == 2:
            self.assertEqual(outputs.read_text(), "")
        else:
            self.assertIn("Rankshift", summary.read_text(encoding="utf-8"))
        return dict(line.split("=") for line in outputs.read_text().splitlines())

    def test_count_only_outputs(self):
        self.assertEqual(self.run_action(0), {
            "queries": "1", "regressions": "0", "lost-pairs": "1", "missing-required": "0",
            "missing-baseline": "0", "missing-candidate": "0",
        })
        for policy in ("loss", "either"):
            self.run_action(1, RS_POLICY=policy)
        counts = self.run_action(1, RS_POLICY="none", RS_EVIDENCE="required")
        self.assertEqual(counts["missing-required"], "1")

    def test_metric_decline_without_loss(self):
        (self.root / "after").write_text("q Q0 x 1 2 v2\nq Q0 canary 2 1 v2")
        self.assertEqual(self.run_action(1, RS_K="2")["regressions"], "1")
        self.run_action(0, RS_POLICY="loss", RS_K="2")

    def test_invalid_inputs_fail_closed(self):
        for key, value in (("RS_POLICY", "skip"), ("RS_K", "0"), ("RS_COMPLETE", ""),
                           ("RS_QRELS", "canary"), ("RS_BASELINE", "."), ("RS_EVIDENCE", "../required"),
                           ("RS_CANDIDATE", str(self.root / "after"))):
            with self.subTest(key=key):
                self.run_action(2, **{key: value})
        (self.root / "after").write_text("canary invalid\n")
        self.run_action(2, RS_POLICY="none")

    def test_coverage(self):
        (self.root / "qrels").write_text("q 0 canary 1\nq 0 new 1\nmissing 0 doc 1")
        self.run_action(2)
        self.assertEqual(self.run_action(0, RS_COMPLETE="false")["missing-candidate"], "1")

    @unittest.skipIf(os.name == "nt", "creating symlinks may require privileges")
    def test_symlink_cannot_leave_workspace(self):
        outside = self.root.parent / "outside"
        outside.write_text("q 0 canary 1")
        (self.root / "link").symlink_to(outside)
        self.run_action(2, RS_QRELS="link")
