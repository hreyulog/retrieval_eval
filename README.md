# Retrieval Evaluation Toolkit Guide

This guide walks you through installing the RAG Evaluation Toolkit, preparing your first dataset, and running your first evaluation.

## ArkTS-CodeSearch BM25 baseline

Download the [frozen repository-split test parquet](https://huggingface.co/datasets/hreyulog/arkts-code-docstring-pro/resolve/e072b24501f56c9882dd6184accc78b97e4f4cd9/repo_split_balanced/test-00000-of-00001.parquet) and run the following from the repository root with Python 3.13. The [BM25 script](evaluate_bm25_jieba.py) uses the [shared ranking and metrics code](retrieval_evaluator.py).

```bash
python -m pip install -r requirements-bm25.txt
python evaluate_bm25_jieba.py --test-parquet test-00000-of-00001.parquet --output bm25_repo.json
```

Each docstring is a query against all 3,116 untruncated test functions. Both queries and functions use jieba 0.42.1 with its default dictionary, precise mode and HMM enabled. Tokens are stripped and lowercased, empty tokens are dropped, and punctuation is retained. The index uses `rank-bm25` 0.2.2 `BM25Okapi` with `k1=1.5`, `b=0.75` and `epsilon=0.25`.

Candidates are ranked by descending score. Equal scores are ordered by ascending zero-based row position in the frozen test file, regardless of which candidate is the target. A rebuild matched the archived rank for every query and gave MRR@5 **0.2280** and Recall@5 **0.3212**.

## Dataset processing 
https://github.com/hreyulog/arkts-codesearch

## Prerequisites

The RAG Evaluation Toolkit requires:

| Requirement | Version | Purpose |
|------------|---------|---------|
| Python | ≥ 3.9 | Core runtime environment |
| pip | Latest | Package installation |



## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/hreyulog/retrieval_eval
cd retrieval_eval
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install the package in editable mode:

```bash
pip install -e .
```

### Step 2.1: For arkts dataset you can run

```python
python download_arkts_ds.py
```


### Step 3: Run evaluation

```bash
evaluator eval-retrieval --dataset ./arktscodesearch --embedding_model google/embeddinggemma-300m
```

---

# Dataset Preparation

Required directory structure:

```
your_dataset/
├── queries.csv
├── index.jsonl
└── annotations.jsonl
```

## queries.csv example

```csv
query_id,query
1,"How to implement binary search in Python?"
2,"What is the difference between list and tuple?"
```

## index.jsonl example

```json
{"doc_id": "doc_001", "doc": "def binary_search(arr, target): ..."}
{"doc_id": "doc_002", "doc": "# Lists are mutable, tuples are immutable ..."}
```

## annotations.jsonl example

```json
{"query_id": "1", "doc_id2rels": {"doc_001": 1.0, "doc_003": 0.5}}
{"query_id": "2", "doc_id2rels": {"doc_002": 1.0}}
```

---

# Running a Retrieval Evaluation

Basic command:

```bash
evaluator eval_retrieval \
  --dataset path/to/your_dataset \
  --embedding_model model_identifier \
  --top_k 5
```



# Output Example

## Console output

```
INFO: recall@5: 0.8234
INFO: precision@5: 0.6543
INFO: mrr: 0.7891
INFO: ndcg@5: 0.8012
INFO: f1@5: 0.7289
```

## JSON output

```json
{
  "recall@5": 0.8234,
  "precision@5": 0.6543,
  "mrr": 0.7891,
  "ndcg@5": 0.8012,
  "f1@5": 0.7289,
  "retrieval_time_sec": 3.2456
}
```

---

# Supported Encoders

- sentence-transformers/all-MiniLM-L6-v2
- automodel:bert-base-uncased:mean
- api:text-embedding-ada-002
- clip:openai/clip-vit-base-patch32

---

## Citation / Preprint


```bibtex
@misc{he2026arktscodesearchopensourcearktsdataset,
      title={ArkTS-CodeSearch: A Open-Source ArkTS Dataset for Code Retrieval}, 
      author={Yulong He and Artem Ermakov and Sergey Kovalchuk and Artem Aliev and Dmitry Shalymov},
      year={2026},
      eprint={2602.05550},
      archivePrefix={arXiv},
      primaryClass={cs.SE},
      url={https://arxiv.org/abs/2602.05550}, 
}
```



## Pyserini BM25 backend

This toolkit can optionally run retrieval with **Pyserini BM25** (Lucene) instead of dense embeddings.

1) Install Pyserini:

```bash
pip install pyserini
```

2) Build (or download) a Pyserini Lucene index for your corpus.

3) Run retrieval evaluation with the Pyserini backend:

```bash
evaluator eval-retrieval   --dataset <DATASET_PATH_OR_NAME>   --embedding_model <IGNORED_FOR_BM25>   --top_k 5   --backend pyserini_bm25   --pyserini_index <PATH_TO_LUCENE_INDEX>
```

Notes:
- The Lucene index document IDs must match the dataset doc IDs used during evaluation.
- `--embedding_model` is still required by the CLI signature but is not used when `--backend pyserini_bm25`.
