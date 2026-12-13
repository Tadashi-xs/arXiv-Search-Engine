from collections import defaultdict


def rrf_fuse(rankings, k=60):
    scores = defaultdict(float)

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1 / (k + rank)

    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))