"""Shared checks for the local CLI and the count-only GitHub Action."""

from src.evaluation.compare import compare
from .inputs import evidence, judgments, paired, ranking


def read(path, parser, *args):
    try:
        with path.open(encoding="utf-8-sig") as stream:
            return parser(stream, *args)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc


def evaluate(files, k, require_complete=False, required_file=None):
    labels = read(files[0], judgments)
    before, after = (read(path, ranking, labels) for path in files[1:])
    missing = {"before": len(labels) - len(before), "after": len(labels) - len(after)}
    if require_complete and any(missing.values()):
        raise ValueError("missing rankings for judged queries")
    required = read(required_file, evidence, labels) if required_file else {}
    report = compare(paired(labels, before, after), k)
    report["missing"] = missing
    report["lost_pairs"] = sum(len(case["lost"]) for case in report["cases"])
    report["required_pairs"] = sum(map(len, required.values()))
    report["missing_required"] = 0
    for case in report["cases"]:
        query = case["id"]
        absent = required.get(query, set()).difference(after.get(query, [])[:k])
        case["missing_required"] = sorted(absent)
        report["missing_required"] += len(absent)
    return report


def blocked(report, *, regression, loss):
    return bool(report["missing_required"] or
                (regression and report["regressions"]) or
                (loss and report["lost_pairs"]))
