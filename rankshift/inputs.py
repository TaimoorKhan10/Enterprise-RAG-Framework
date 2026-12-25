"""Strict, line-numbered readers for qrels and scored run files."""

from collections import defaultdict
from decimal import Decimal, InvalidOperation


def _rows(lines):
    for number, line in enumerate(lines, 1):
        if line.strip():
            yield number, line.split()


def _number(value, number):
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"line {number}: invalid score") from None
    if not result.is_finite() or "_" in value:
        raise ValueError(f"line {number}: expected finite decimal score")
    return result


def judgments(lines):
    """Accept 4-column qrels or headered 3-column BEIR judgments."""
    labels = defaultdict(set)
    seen = set()
    beir = False
    for index, (number, fields) in enumerate(_rows(lines)):
        if index == 0 and fields == ["query-id", "corpus-id", "score"]:
            beir = True
            continue
        if beir and len(fields) == 3:
            query, doc, score = fields
        elif not beir and len(fields) == 4:
            query, _, doc, score = fields
        else:
            raise ValueError(f"line {number}: invalid qrels columns")
        if (query, doc) in seen:
            raise ValueError(f"line {number}: repeated judgment")
        seen.add((query, doc))
        labels[query]
        if _number(score, number) > 0:
            labels[query].add(doc)
    if not labels:
        raise ValueError("no judgments")
    if any(not docs for docs in labels.values()):
        raise ValueError("each query must have at least one positive judgment")
    return dict(labels)


def ranking(lines, labels):
    """Use score order and a deterministic ID tie-break. Do not blend runs."""
    scores = defaultdict(dict)
    tag = None
    for number, fields in _rows(lines):
        if len(fields) != 6 or fields[1] != "Q0":
            raise ValueError(f"line {number}: expected qid Q0 docid rank score tag")
        query, _, doc, rank, score, name = fields
        if query not in labels:
            raise ValueError(f"line {number}: query absent from judgments")
        if not rank.isascii() or not rank.isdigit():
            raise ValueError(f"line {number}: expected a nonnegative rank")
        if tag is not None and tag != name:
            raise ValueError(f"line {number}: multiple run tags")
        tag = name
        if doc in scores[query]:
            raise ValueError(f"line {number}: repeated document for query")
        scores[query][doc] = _number(score, number)
    if not scores:
        raise ValueError("empty run")
    # Stable sort preserves ascending document IDs for equal scores.
    return {q: sorted(sorted(docs), key=docs.get, reverse=True) for q, docs in scores.items()}


def paired(labels, before, after):
    """Anchor evaluation to judgments. A missing query contributes a miss."""
    for q in sorted(labels):
        yield {"id": q, "relevant": sorted(labels[q]),
               "before": before.get(q, []), "after": after.get(q, [])}


def evidence(lines, labels):
    """Read a nonempty subset of positive judgments required in the candidate."""
    required = defaultdict(set)
    for number, fields in _rows(lines):
        if len(fields) != 2:
            raise ValueError(f"line {number}: expected query and document IDs")
        query, doc = fields
        if doc not in labels.get(query, ()):
            raise ValueError(f"line {number}: evidence requires a positive judgment")
        if doc in required[query]:
            raise ValueError(f"line {number}: repeated evidence pair")
        required[query].add(doc)
    if not required:
        raise ValueError("no required evidence")
    return dict(required)
