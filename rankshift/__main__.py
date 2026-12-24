"""Compare scored retrieval runs with binary judgments from a local checkout."""

import argparse
import json
from pathlib import Path
import sys

from src.evaluation.compare import compare, render
from .inputs import judgments, paired, ranking
from .report import html


def read(path, parser, *args):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return parser(stream, *args)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="QRELS BASELINE CANDIDATE")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--html", type=Path, help="create a new self-contained HTML report")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--require-complete", action="store_true", help="reject missing query rankings")
    args = parser.parse_args(argv)
    if args.demo and not args.files:
        files = [Path(__file__).parent / "fixtures" / f for f in ("qrels.tsv", "before.run", "after.run")]
    elif not args.demo and len(args.files) == 3:
        files = args.files
    else:
        parser.error("provide --demo or exactly three files")
    try:
        labels = read(files[0], judgments)
        before, after = (read(path, ranking, labels) for path in files[1:])
        missing = {"before": len(labels)-len(before), "after": len(labels)-len(after)}
        if args.require_complete and any(missing.values()):
            raise ValueError("missing rankings for judged queries")
        report = compare(paired(labels, before, after), args.k)
        report["missing"] = missing
        report["demo"] = args.demo
        if args.html:
            with args.html.open("x", encoding="utf-8") as output:
                output.write(html(report))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if any(missing.values()):
        print(f"Missing rankings counted as misses: {missing}", file=sys.stderr)
    print(json.dumps(report, ensure_ascii=True) if args.json else render(report))
    return int(args.fail_on_regression and report["regressions"] > 0)


if __name__ == "__main__":
    sys.exit(main())
