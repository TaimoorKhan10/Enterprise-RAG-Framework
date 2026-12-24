"""Compare paired retrieval rankings using document IDs and binary relevance."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean

from .metrics import RetrievalMetrics


def _scores(relevant: list[str], ranking: list[str], k: int) -> dict[str, float]:
    return {
        "recall": RetrievalMetrics.recall_at_k(relevant, ranking, k),
        "rr": RetrievalMetrics.mean_reciprocal_rank(relevant, ranking[:k]),
        "ndcg": RetrievalMetrics.ndcg_at_k(relevant, ranking, k),
    }


def _valid_id(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def _validate(row: dict, seen: set[str]) -> None:
    if not isinstance(row, dict) or not _valid_id(row.get("id")):
        raise ValueError("expected a printable nonempty query id")
    if row["id"] in seen:
        raise ValueError("duplicate query id")
    for field in ("relevant", "before", "after"):
        ids = row.get(field)
        if not isinstance(ids, list) or not all(map(_valid_id, ids)):
            raise ValueError(f"{field} must be a list of nonempty string IDs")
    if not row["relevant"]:
        raise ValueError("at least one relevant document is required")
    seen.add(row["id"])


def _direction(before: dict, after: dict) -> str:
    changes = {
        1 if after[key] > old else -1
        for key, old in before.items()
        if not math.isclose(after[key], old, abs_tol=1e-12)
    }
    if not changes:
        return "flat"
    if len(changes) > 1:
        return "mixed"
    return "down" if -1 in changes else "up"


def compare(rows: Iterable[dict], k: int = 3) -> dict:
    """Give each query one vote. An improvement cannot cancel a CI failure."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    seen = set()
    cases = []
    for index, row in enumerate(rows, 1):
        try:
            _validate(row, seen)
        except ValueError as exc:
            raise ValueError(f"case {index}: {exc}") from exc

        gold = row["relevant"]
        before = _scores(gold, row["before"], k)
        after = _scores(gold, row["after"], k)
        old_hits = set(gold).intersection(row["before"][:k])
        new_hits = set(gold).intersection(row["after"][:k])
        cases.append({
            "id": row["id"],
            "status": _direction(before, after),
            "before": before,
            "after": after,
            "lost": sorted(old_hits - new_hits),
            "gained": sorted(new_hits - old_hits),
        })
    if not cases:
        raise ValueError("no query pairs to compare")
    means = {
        side: {
            metric: fmean(case[side][metric] for case in cases)
            for metric in ("recall", "rr", "ndcg")
        }
        for side in ("before", "after")
    }
    return {
        "k": k,
        "queries": len(cases),
        "regressions": sum(case["status"] in ("down", "mixed") for case in cases),
        "means": means,
        "cases": cases,
    }


def _unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate JSON field")
    return row


def read_pairs(lines: Iterable[str]):
    for lineno, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line, object_pairs_hook=_unique_fields)
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc}") from exc


def render(report: dict) -> str:
    old, new = report["means"]["before"], report["means"]["after"]
    lines = [
        f"{report['queries']} queries | top {report['k']} | "
        f"{report['regressions']} with a regression",
        f"Recall  {old['recall']:.3f} -> {new['recall']:.3f}    "
        f"MRR  {old['rr']:.3f} -> {new['rr']:.3f}    "
        f"nDCG  {old['ndcg']:.3f} -> {new['ndcg']:.3f}",
    ]
    for case in report["cases"]:
        if case["status"] == "flat" and not (case["lost"] or case["gained"]):
            continue
        details = []
        for metric in ("recall", "rr", "ndcg"):
            a, b = case["before"][metric], case["after"][metric]
            if not math.isclose(a, b, abs_tol=1e-12):
                details.append(f"{metric} {a:.3f} -> {b:.3f}")
        for field in ("lost", "gained"):
            if case[field]:
                details.append(f"{field} {', '.join(case[field])}")
        lines.append(f"{case['status'].upper():5} {case['id']}  " + " | ".join(details))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", help="paired JSONL file, or - for standard input")
    parser.add_argument("--k", type=int, default=3, help="cutoff rank (default 3)")
    parser.add_argument("--json", action="store_true", help="include every query as JSON")
    parser.add_argument("--fail-on-regression", action="store_true",
                        help="exit 1 if any query loses recall, RR or nDCG")
    args = parser.parse_args(argv)
    try:
        if args.pairs == "-":
            report = compare(read_pairs(sys.stdin), args.k)
        else:
            with Path(args.pairs).open(encoding="utf-8-sig") as stream:
                report = compare(read_pairs(stream), args.k)
    except (OSError, ValueError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=True) if args.json else render(report))
    return int(args.fail_on_regression and report["regressions"] > 0)


if __name__ == "__main__":
    sys.exit(main())
