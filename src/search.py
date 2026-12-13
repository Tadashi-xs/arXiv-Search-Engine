from pathlib import Path
from functools import cached_property
import pickle

import numpy as np
import pandas as pd

from src.preprocessing import tokenize
from src.bm25 import build_index, bm25_with_tokenizer
from src.fusion import rrf_fuse


class SearchEngine:
    def __init__(self, data_dir, nprobe=32):
        self.data_dir = Path(data_dir)
        self.corpus = pd.read_json(
            self.data_dir / "corpus.jsonl",
            lines=True,
            dtype={"doc_id": str}
        ).set_index("doc_id")
        self.docs = self.corpus["text"].to_dict()
        self.nprobe = nprobe

    @cached_property
    def index(self):
        cache_path = self.data_dir / "bm25_index.pkl"
        paths = [self.data_dir / "corpus.jsonl", Path(__file__).with_name("bm25.py"), Path(__file__).with_name("preprocessing.py")]
        signature = tuple((path.stat().st_size, path.stat().st_mtime_ns) for path in paths)

        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    cache = pickle.load(f)
                if cache["signature"] == signature:
                    return cache["index"]
            except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError):
                pass

        index = build_index(self.docs)
        temp_path = cache_path.with_suffix(".tmp")
        with temp_path.open("wb") as f:
            pickle.dump({"signature": signature, "index": index}, f, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(cache_path)
        return index

    @cached_property
    def doc_ids(self):
        return np.load(self.data_dir / "doc_ids.npy")

    @cached_property
    def doc_embeddings(self):
        return np.load(self.data_dir / "doc_embeddings.npy")

    @cached_property
    def ivf(self):
        with np.load(self.data_dir / "ivf_index.npz") as index:
            return dict(index)

    @cached_property
    def centroids(self):
        return self.ivf["centroids"]

    @cached_property
    def inverted_lists(self):
        labels = self.ivf["labels"]
        return [np.where(labels == i)[0] for i in range(len(self.centroids))]

    @cached_property
    def dense_model(self):
        from src.dense import load_dense_model
        return load_dense_model()

    @cached_property
    def cross_encoder(self):
        from src.reranker import load_cross_encoder
        return load_cross_encoder()

    def prepare(self, method):
        if method not in ["bm25", "dense", "ivf", "hybrid", "reranked", "final"]:
            raise ValueError(f"Unknown method: {method}")

        if method in ["ivf", "final"]:
            if not 1 <= self.nprobe <= len(self.centroids):
                raise ValueError("Invalid nprobe")
            _ = self.inverted_lists

        if method in ["bm25", "hybrid", "reranked", "final"]:
            _ = self.index

        if method in ["dense", "ivf", "hybrid", "reranked", "final"]:
            _ = self.doc_ids
            _ = self.doc_embeddings
            _ = self.dense_model

        if method in ["ivf", "final"]:
            from src.ann import ivf_search

        if method in ["reranked", "final"]:
            _ = self.cross_encoder

    def bm25(self, query, k=100):
        return bm25_with_tokenizer(query, tokenize, self.index)[:k]

    def dense(self, query, k=100, use_ivf=False):
        from src.dense import encode_texts, dense_search

        q = encode_texts(self.dense_model, [query])[0]

        if use_ivf:
            from src.ann import ivf_search

            top, _ = ivf_search(q, self.doc_embeddings, self.centroids, self.inverted_lists, self.nprobe, k=k)
            return self.doc_ids[top].tolist()

        return dense_search(q, self.doc_embeddings, self.doc_ids, k=k)

    def hybrid(self, query, k=100, use_ivf=False):
        bm25_ranking = self.bm25(query, k)
        dense_ranking = self.dense(query, k, use_ivf)
        return rrf_fuse([bm25_ranking, dense_ranking])[:k]

    def search(self, query, method="final", k=10, depth=100):
        if not query.strip():
            return []

        if method == "bm25":
            return self.bm25(query, k)

        if method == "dense":
            return self.dense(query, k)

        if method == "ivf":
            return self.dense(query, k, use_ivf=True)

        candidate_k = max(100, k, depth)

        if method == "hybrid":
            return self.hybrid(query, candidate_k)[:k]

        if method in ["reranked", "final"]:
            from src.reranker import rerank

            ranking = self.hybrid(query, k=candidate_k, use_ivf=(method == "final"))
            reranked = rerank(self.cross_encoder, query, ranking, self.docs, k=depth)
            return (reranked + ranking[depth:])[:k]

        raise ValueError(f"Unknown method: {method}")

    def search_results(self, query, method="final", k=10, depth=100):
        ranking = self.search(query, method, k, depth)
        results = self.corpus.loc[ranking, ["title", "abstract", "url"]].reset_index()
        results.insert(0, "rank", range(1, len(results) + 1))
        return results
