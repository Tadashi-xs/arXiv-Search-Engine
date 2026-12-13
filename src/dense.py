from sentence_transformers import SentenceTransformer


def load_dense_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def encode_texts(model, texts, batch_size=64, show_progress_bar=False):
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=True
    )


def dense_search(query_embedding, doc_embeddings, doc_ids, k=100):
    scores = doc_embeddings @ query_embedding

    ranking = sorted(zip(doc_ids, scores.astype(float).tolist()), key=lambda x: (-x[1], x[0]))

    return [doc_id for doc_id, _ in ranking[:k]]