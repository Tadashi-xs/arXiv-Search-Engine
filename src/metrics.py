import math
import numpy as np


def ndcg_at_k(ranking, query_qrels, k=10):
    dcg = 0.0

    for rank, doc_id in enumerate(ranking[:k], start=1):
        rel = query_qrels.get(doc_id, 0)
        gain = 2 ** rel - 1
        dcg += gain / math.log2(rank + 1)

    ideal_rels = sorted(query_qrels.values(), reverse=True)[:k]

    idcg = sum((2 ** rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))

    if idcg == 0:
        return 0.0

    return dcg / idcg


def average_precision(ranking, query_qrels):
    relevant_docs = {doc_id for doc_id, rel in query_qrels.items() if rel >= 1}

    if not relevant_docs:
        return 0.0

    relevant_found = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            relevant_found += 1
            precision_sum += relevant_found / rank

    return precision_sum / len(relevant_docs)


def reciprocal_rank(ranking, query_qrels):
    relevant_docs = {doc_id for doc_id, rel in query_qrels.items() if rel == 2}

    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            return 1 / rank

    return 0.0


def evaluate(rankings, qrels):
    ndcg = []
    ap = []
    rr = []

    for query_id, query_qrels in qrels.items():
        ranking = rankings.get(query_id, [])

        ndcg.append(ndcg_at_k(ranking, query_qrels))
        ap.append(average_precision(ranking, query_qrels))
        rr.append(reciprocal_rank(ranking, query_qrels))

    return {"nDCG@10": np.mean(ndcg), "MAP": np.mean(ap), "MRR": np.mean(rr)}