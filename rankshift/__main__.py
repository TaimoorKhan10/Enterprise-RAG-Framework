"""Compare scored retrieval runs with binary judgments from a local checkout."""

import argparse
import json
from pathlib import Path
import sys

from src.evaluation.compare import render
from .checks import blocked, evaluate
from .report import html


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="QRELS BASELINE CANDIDATE")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--html", type=Path, help="create a new self-contained HTML report")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--require-complete", action="store_true", help="reject missing query rankings")
    parser.add_argument("--fail-on-loss", action="store_true",
                        help="exit 1 when a relevant document leaves the top k")
    parser.add_argument("--require-evidence", type=Path, metavar="FILE",
                        help="require these query/document pairs in the candidate top k")
    args = parser.parse_args(argv)
    if args.demo and not args.files:
        files = [Path(__file__).parent / "fixtures" / f for f in ("qrels.tsv", "before.run", "after.run")]
    elif not args.demo and len(args.files) == 3:
        files = args.files
    else:
        parser.error("provide --demo or exactly three files")
    try:
        report = evaluate(files, args.k, args.require_complete, args.require_evidence)
        missing = report["missing"]
        report["demo"] = args.demo
        if args.html:
            with args.html.open("x", encoding="utf-8") as output:
                output.write(html(report))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if any(missing.values()):
        print(f"Missing rankings counted as misses: {missing}", file=sys.stderr)
    print(json.dumps(report, ensure_ascii=True) if args.json else render(report))
    if not args.json and args.require_evidence:
        print(f"Missing required pairs: {report['missing_required']}")
        for case in report["cases"]:
            if case["missing_required"]:
                print(f"{case['id']}  missing {', '.join(case['missing_required'])}")
    return int(blocked(report, regression=args.fail_on_regression, loss=args.fail_on_loss))


if __name__ == "__main__":
    sys.exit(main())
