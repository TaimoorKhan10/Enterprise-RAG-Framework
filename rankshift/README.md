# Rankshift

[**Explore the demo report**](https://runspan.publicmug1.chatgpt.site/rankshift.html) · [See the judgments](fixtures/qrels.tsv)

**Find the queries that lost evidence when you changed a retriever.** Compare two scored runs against the same relevance judgments. Generate a filterable HTML report, JSON for downstream checks or an exit code for CI. Python 3.10+ is the only requirement.

## Try the four-query benchmark

```bash
git clone https://github.com/TaimoorKhan10/Enterprise-RAG-Framework.git
cd Enterprise-RAG-Framework
python -S -m rankshift --demo --html review.html
```

Open `review.html` locally. The synthetic API documentation benchmark has **identical aggregate scores** before and after. Recall@3 and MRR@3 are 0.625, and nDCG@3 rounds to 0.561. Two different failure modes are easy to miss.

| Report filter | What it reveals |
| --- | --- |
| Regressions | The current API limit guide fell from first to fourth. A gain on timeouts offsets the loss at the cutoff. |
| Lost evidence | Pagination swaps one relevant guide for another. None of the three metrics changes on that query. |

Try `python -S -m rankshift --demo --k 4`. Mean recall rises from 0.625 to 0.875. The request-limit query still has a worse reciprocal rank. Raising the cutoff can recover the document while leaving a ranking regression.

## Bring two run files

```bash
python -S -m rankshift rankshift/fixtures/qrels.tsv \
  rankshift/fixtures/before.run rankshift/fixtures/after.run \
  --k 3 --json --require-complete --fail-on-regression
```

The example deliberately exits 1. Omit `--fail-on-regression` to report without blocking. Use a new filename for each HTML export. Existing files are never overwritten.

- **Labels** can be [four-column judgments](https://trec.nist.gov/data/qrels_eng/) (`query iteration document grade`) or [BEIR-style TSV](https://github.com/beir-cellar/beir) with header `query-id corpus-id score`. A grade above zero means relevant. Every judged query must have a positive label.
- **Run files** use whitespace-separated `query Q0 document rank score tag`. One tag per file. Higher scores come first. Equal scores use ascending document ID, ignoring the supplied rank. Files can be unordered. The tie policy and binary grading can differ from other evaluators.
- **Coverage** follows the labels. Missing query rankings count as empty lists and produce a warning. Use `--require-complete` to reject them. An entirely empty run, an unjudged query, duplicate query-document pairs or nonfinite scores are errors. Unjudged documents receive no relevance credit.
- **Exit codes** are 0 for a valid report, 1 for a requested regression gate that found a decline on any metric for any query, and 2 for invalid input or an output error. Mixed results count as regressions. A flat document swap alone does not.

The report contains query and document identifiers. Use opaque IDs and review before sharing. No script, server, model or external asset is needed. For paired JSONL rankings without scores, use the [existing comparator](../README.md#compare-your-own-retrieval-runs).

## Verify

```bash
python -S -m unittest rankshift.test_rankshift -v
```

[Input validation](inputs.py) · [Shared scoring](../src/evaluation/compare.py) · [Report renderer](report.py) · [Synthetic fixtures](fixtures/)
