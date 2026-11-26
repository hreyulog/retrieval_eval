"""Final benchmark ranking and metric rules, independent of gold identity."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

TIE_RULE = 'score descending, fixed candidate row ID ascending (no gold preference)'
METRICS = ('mrr@5', 'ndcg@5', 'recall@1', 'recall@5')

def stable_ranks(scores, gold_indices=None, candidate_ids=None):
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = scores[None, :]
    nq, nc = scores.shape
    if gold_indices is None:
        assert nq == nc
        gold_indices = np.arange(nq)
    gold_indices = np.asarray(gold_indices, dtype=np.int64)
    ids = np.arange(nc) if candidate_ids is None else np.asarray(candidate_ids)
    assert len(ids) == nc and len(np.unique(ids)) == nc
    assert len(gold_indices) == nq and np.all((gold_indices >= 0) & (gold_indices < nc))
    assert np.isfinite(scores).all()
    gold = scores[np.arange(nq), gold_indices]
    ahead = (scores > gold[:, None]) | ((scores == gold[:, None]) & (ids[None, :] < ids[gold_indices, None]))
    return ahead.sum(axis=1).astype(np.int64) + 1

def metrics_from_ranks(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    assert len(ranks) and np.all(ranks >= 1) and np.isfinite(ranks).all()
    return {'count': int(len(ranks)), 'mrr': float(np.mean(1/ranks)),
            'mrr@5': float(np.mean(np.where(ranks <= 5, 1/ranks, 0))),
            'ndcg@5': float(np.mean(np.where(ranks <= 5, 1/np.log2(ranks+1), 0))),
            'recall@1': float(np.mean(ranks == 1)), 'recall@5': float(np.mean(ranks <= 5)),
            'median_rank': float(np.median(ranks)), 'mean_rank': float(np.mean(ranks))}

def language_group(text):
    cn = len(re.findall(r'[\u4e00-\u9fff]', str(text)))
    en = len(re.findall(r'[A-Za-z]', str(text)))
    if cn and en:
        return 'Mixed (CN-dominant)' if cn > en else 'Mixed (EN-dominant)' if en > cn else 'Mixed (balanced)'
    return 'Pure Chinese' if cn else 'Pure English' if en else 'Other'

def summarize_slices(frame, ranks):
    frame = frame.reset_index(drop=True).fillna('')
    qlength = frame.docstring.str.len()
    clength = frame.function.str.len()
    metadata = pd.DataFrame({'language': frame.docstring.map(language_group),
        'query_length': pd.cut(qlength, [-1,19,49,99,np.inf], labels=['Short (<20)','Medium (20--49)','Long (50--99)','Very long (>=100)']),
        'code_length': pd.cut(clength, [-1,99,299,599,np.inf], labels=['Short (<100)','Medium (100--299)','Long (300--599)','Very long (>=600)'])})
    result = {'overall': metrics_from_ranks(ranks)}
    for dimension in metadata.columns:
        result[dimension] = {}
        for category, indices in metadata.groupby(dimension, sort=False, observed=True).groups.items():
            ix = np.asarray(indices, dtype=int)
            values = metrics_from_ranks(np.asarray(ranks)[ix])
            if dimension.endswith('length'):
                values['average_characters'] = float((qlength if dimension == 'query_length' else clength).iloc[ix].mean())
            result[dimension][str(category)] = values
        assert sum(x['count'] for x in result[dimension].values()) == len(frame)
    return result

def verify_sorted_ranks(scores, ranks):
    """Independent full ranking check for canonical row IDs and diagonal gold."""
    order = np.argsort(-scores, axis=1, kind='stable')
    assert np.array_equal((order == np.arange(len(ranks))[:,None]).argmax(1)+1, ranks)
    return order

def boundary_checks():
    # Changing which item is gold does not change the candidate ordering.
    scores = np.zeros((3,3), dtype=np.float64)
    ids = np.array([20,5,10])
    assert np.array_equal(stable_ranks(scores, np.arange(3), ids), [3,1,2])
    perm = np.array([1,2,0])
    assert np.array_equal(stable_ranks(scores[:,perm], np.argsort(perm), ids[perm]), [3,1,2])
    assert stable_ranks(np.array([[2.,2.,1.]]), [1])[0] == 2
    m = metrics_from_ranks(np.array([1,5,6]))
    assert abs(m['mrr@5'] - 0.4) < 1e-12 and abs(m['recall@5'] - 2/3) < 1e-12
    assert abs(m['ndcg@5'] - (1+1/np.log2(6))/3) < 1e-12
