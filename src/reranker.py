from sentence_transformers import CrossEncoder


def load_cross_encoder():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def judge_scores(model, query, doc_ids, docs):
    if not doc_ids:
        return []

    pairs = [(query, docs[doc_id]) for doc_id in doc_ids]

    scores = model.predict(pairs, batch_size=32, show_progress_bar=False)

    return list(zip(doc_ids, scores.tolist()))


def rerank(model, query, ranking, docs, k=100):
    scored = judge_scores(model, query, ranking[:k], docs)

    scored = sorted(scored, key=lambda x: (-x[1], x[0]))

    return [doc_id for doc_id, _ in scored]