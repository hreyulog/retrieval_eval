import argparse
import json
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from retrieval_evaluator import TIE_RULE, stable_ranks, metrics_from_ranks


def tokenize(text):
    return [token.strip().lower() for token in jieba.lcut(str(text)) if token.strip()]


parser = argparse.ArgumentParser()
parser.add_argument("--test-parquet", default="repo_split_balanced_test.parquet")
parser.add_argument("--output", default="bm25_jieba_result.json")
args = parser.parse_args()

frame = pd.read_parquet(args.test_parquet, columns=["docstring", "function"])
queries = [tokenize(text) for text in frame.docstring.fillna("")]
documents = [tokenize(text) for text in frame.function.fillna("")]
bm25 = BM25Okapi(documents)
ranks = []
for gold_index, query in enumerate(queries):
    scores = bm25.get_scores(query)
    # Rank the entire pool by fixed candidate IDs; gold has no tie preference.
    rank = int(stable_ranks(scores, [gold_index])[0])
    ranks.append(rank)
ranks = np.asarray(ranks)
result = {
    "model": "BM25Okapi",
    "tokenizer": "jieba",
    "split": args.test_parquet,
    "num_examples": len(frame),
    "protocol": {
        "training": "none (zero-shot lexical retrieval)",
        "direction": "docstring_to_function",
        "candidate_pool": len(frame),
        "tie_handling": TIE_RULE,
        "candidate_ids": "fixed row IDs in the frozen test parquet",
    },
    **metrics_from_ranks(ranks),
}
Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
