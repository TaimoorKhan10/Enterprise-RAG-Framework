# Enterprise RAG Framework

**Find the queries that got worse after a retrieval change.** Compare two sets of ranked document IDs before switching an embedding model, reranker or chunking strategy. The comparison runs locally using Python 3.10+ and the standard library.

## Rankshift

[**Open the interactive report**](https://runspan.publicmug1.chatgpt.site/rankshift.html)

[Rankshift](rankshift/) reads scored TREC-style runs and BEIR-style judgments. Generate a filterable HTML report with no model or server. In the synthetic API documentation example, all three averages stay flat while one query loses its best result and another swaps two relevant guides.

```bash
git clone https://github.com/TaimoorKhan10/Enterprise-RAG-Framework.git
cd Enterprise-RAG-Framework
python -S -m rankshift --demo --html review.html
```

Open `review.html` and switch between **Regressions** and **Lost evidence**. [Gate lost evidence in GitHub Actions](rankshift/#protect-evidence-in-ci) or [use your own run files](rankshift/#bring-two-run-files). You can also [compare paired JSONL](#compare-your-own-retrieval-runs).

## Reproduce a hidden regression

![Recall at three stays at 75 percent. One query loses the refund policy and another gains the address guide.](docs/images/rank-change.svg)

```bash
git clone https://github.com/TaimoorKhan10/Enterprise-RAG-Framework.git
cd Enterprise-RAG-Framework
python -m src.evaluation.compare examples/retrieval_changes.jsonl
```

The [four synthetic queries](examples/retrieval_changes.jsonl) produce identical averages across all three metrics. An improvement on address changes offsets a missed refund policy.

```text
4 queries | top 3 | 1 with a regression
Recall  0.750 -> 0.750    MRR  0.625 -> 0.625    nDCG  0.658 -> 0.658
DOWN  refund-window  recall 1.000 -> 0.000 | rr 1.000 -> 0.000 | ndcg 1.000 -> 0.000 | lost refund-v3
UP    change-address  recall 0.000 -> 1.000 | rr 0.000 -> 1.000 | ndcg 0.000 -> 1.000 | gained address
```

Try `--k 4`. The missing policy returns at rank four. Average recall improves to 1.0, yet the first relevant result for that query has slipped three positions.

## Compare your own retrieval runs

Use one JSON object per line. Give each query a unique string ID, at least one relevant document ID and two ranked lists, best result first. Empty rankings are valid misses. Use stable IDs across both runs. If you change chunk boundaries, map chunks to shared source IDs before comparing.

```json
{"id":"refund-window","relevant":["refund-v3"],"before":["refund-v3","faq"],"after":["refund-v1","faq"]}
```

```bash
python -m src.evaluation.compare pairs.jsonl --k 5 --json --fail-on-regression
```

Use `-` for standard input. JSON output includes every query, its before and after scores, and the relevant IDs lost or gained at the cutoff. Input text and model responses are unnecessary. Use opaque IDs if reports will appear in public logs.

| Metric at k | What counts |
| --- | --- |
| Recall | Fraction of unique relevant IDs found in the first k positions |
| Reciprocal rank | 1 divided by the first relevant rank, or 0 on a miss. MRR is the average across queries. |
| nDCG | Binary relevance with a logarithmic rank discount, normalized by the ideal ranking |

Each query has equal weight. Repeated hits consume rank positions and earn credit once. A query is **mixed** if one metric improves while another declines. Swapping equally ranked relevant documents can leave scores flat. The report still lists the exchanged IDs.

**CI behavior** — A valid comparison exits 0 by default. With `--fail-on-regression`, any query with a lower score in any metric exits 1, including mixed results. Missing, empty or invalid input exits 2. This measures retrieval quality against your labels. It cannot establish whether the final answer is correct.

## Run a real BM25 comparison

Increasing the minimum token length can drop meaningful short terms. Here the retriever loses “EU” and the generic policy wins a tie. Run this from the repository root without installing a model.

```python
from src.evaluation.compare import compare, render
from src.retrieval.sparse.bm25_retriever import BM25Retriever

def search(min_length):
    index = BM25Retriever({"min_token_length": min_length})
    index.add_documents([
        {"id": "global", "text": "Refund policy"},
        {"id": "eu", "text": "EU refund policy"},
    ])
    return [hit["id"] for hit in index.search("EU refund")]

pair = {"id": "eu-refund", "relevant": ["eu"], "before": search(2), "after": search(3)}
print(render(compare([pair], k=1)))
```

## Explore the full pipeline

The standalone comparator works with any retriever. The wider project includes experimental components for a retrieval-augmented generation pipeline. These components have additional dependencies, and some require model downloads or provider credentials.

| Stage | Source |
| --- | --- |
| Document processing | [Processor](src/document_processing/processor.py) |
| Search | [Retrieval engine](src/retrieval/engine.py) · [BM25](src/retrieval/sparse/bm25_retriever.py) · [FAISS](src/retrieval/vector_stores/faiss_store.py) |
| Context and answers | [Augmenter](src/augmentation/augmenter.py) · [Generator](src/generation/generator.py) |
| Evaluation | [Metrics](src/evaluation/metrics.py) · [Rank comparison](src/evaluation/compare.py) · [Evaluation suite](src/evaluation/evaluator.py) |

For the wider pipeline, start in a fresh virtual environment and install `python -m pip install -r requirements.txt`. The [RAGSystem entry point](src/enterprise_rag.py) exposes `index_documents`, `query` and `evaluate`. See the [architecture notes](docs/architecture.md) for design background.

## Tests and contributions

Run the offline checks from the repository root.

```bash
python -m unittest discover -s tests -p test_retrieval_compare.py
```

A useful contribution is a small synthetic ranking pair that exposes a missed failure. Include its expected scores or lost IDs and a regression test. Keep production queries and customer documents out of fixtures.

## Citation

```bibtex
@software{enterprise_rag_framework,
  author = {Khan, Taimoor},
  title = {Enterprise-RAG-Framework},
  url = {https://github.com/TaimoorKhan10/Enterprise-RAG-Framework},
  year = {2025},
}
```
