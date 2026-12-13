import argparse
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from tqdm.auto import tqdm

from src.bm25 import build_index, bm25_with_tokenizer
from src.preprocessing import tokenize
from src.fusion import rrf_fuse
from src.metrics import evaluate, ndcg_at_k, average_precision, reciprocal_rank
from src.significance import paired_randomization_test, paired_bootstrap_ci

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "results" / "reproduced"
SEED = 20260605
TOP_K = 100
NPROBE = 32

MODELS = {
    "BM25": "bm25",
    "Dense": "dense",
    "Hybrid": "hybrid",
    "Hybrid + Cross-encoder": "reranked",
    "Final": "final"
}

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Reproduce search experiments")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--pq", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1" if args.offline else "0"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_VERBOSITY"] = "error"
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"

    import torch
    from transformers.utils import logging as transformers_logging
    from src.dense import load_dense_model, encode_texts, dense_search
    from src.reranker import load_cross_encoder, rerank
    from src.ann import build_ivf, ivf_search, train_pq

    transformers_logging.disable_progress_bar()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index_dir = OUTPUT_DIR / "indexes"
    index_dir.mkdir(exist_ok=True)

    corpus = pd.read_json(DATA_DIR / "corpus.jsonl", lines=True, dtype={"doc_id": str})
    queries = pd.read_csv(DATA_DIR / "queries.csv")
    qrels_df = pd.read_csv(DATA_DIR / "qrels.csv", dtype={"doc_id": str})

    assert corpus["doc_id"].is_unique
    assert queries["query_id"].is_unique
    assert qrels_df["relevance"].isin([0, 1, 2]).all()
    assert not qrels_df.duplicated(["query_id", "doc_id"]).any()
    assert qrels_df["doc_id"].isin(corpus["doc_id"]).all()

    docs = corpus.set_index("doc_id")["text"].to_dict()
    query_texts = queries.set_index("query_id")["query"].to_dict()
    doc_ids = np.array(sorted(docs))
    query_ids = sorted(query_texts)
    qrels = {query_id: group.set_index("doc_id")["relevance"].to_dict() for query_id, group in qrels_df.groupby("query_id")}
    assert set(qrels) == set(query_ids)

    console.rule("[bold cyan]Reproduce experiments")
    console.print(f"Documents: {len(docs):,} | Queries: {len(query_ids)} | Judgments: {len(qrels_df)}")

    with console.status("Building BM25 index..."):
        index = build_index(docs)

    with console.status("Loading neural models..."):
        dense_model = load_dense_model()
        cross_encoder = load_cross_encoder()

    console.print("[cyan]Encoding documents[/cyan]")
    doc_embeddings = encode_texts(dense_model, [docs[doc_id] for doc_id in doc_ids], show_progress_bar=True)
    np.save(index_dir / "doc_ids.npy", doc_ids)
    np.save(index_dir / "doc_embeddings.npy", doc_embeddings)

    nlist = round(np.sqrt(len(doc_ids)))
    if NPROBE > nlist:
        raise ValueError("NPROBE exceeds the number of IVF clusters")

    with console.status("Building IVF index..."):
        centroids, inverted_lists = build_ivf(doc_embeddings, nlist=nlist)
        labels = np.empty(len(doc_ids), dtype=np.int32)
        for i, ids in enumerate(inverted_lists):
            labels[ids] = i
        np.savez(index_dir / "ivf_index.npz", centroids=centroids, labels=labels, nprobe=NPROBE)

    if args.pq:
        with console.status("Building PQ index..."):
            codebooks, codes, _ = train_pq(doc_embeddings, m=16, k=256)
            np.savez(index_dir / "pq_index.npz", codebooks=codebooks, codes=codes, m=16, k=256)

    rankings = {name: {} for name in MODELS}
    times = {name: [] for name in MODELS}
    query_embeddings = []

    for query_id in tqdm(query_ids, desc="Evaluating queries"):
        query = query_texts[query_id]

        start = perf_counter()
        bm25 = bm25_with_tokenizer(query, tokenize, index)[:TOP_K]
        bm25_time = perf_counter() - start

        start = perf_counter()
        q = encode_texts(dense_model, [query])[0]
        dense = dense_search(q, doc_embeddings, doc_ids, k=TOP_K)
        dense_time = perf_counter() - start
        query_embeddings.append(q)

        start = perf_counter()
        hybrid = rrf_fuse([bm25, dense])[:TOP_K]
        fusion_time = perf_counter() - start

        start = perf_counter()
        reranked = rerank(cross_encoder, query, hybrid, docs, k=TOP_K)
        rerank_time = perf_counter() - start

        start = perf_counter()
        final_bm25 = bm25_with_tokenizer(query, tokenize, index)[:TOP_K]
        final_q = encode_texts(dense_model, [query])[0]
        top, _ = ivf_search(final_q, doc_embeddings, centroids, inverted_lists, NPROBE, k=TOP_K)
        ivf = doc_ids[top].tolist()
        final_candidates = rrf_fuse([final_bm25, ivf])[:TOP_K]
        final = rerank(cross_encoder, query, final_candidates, docs, k=TOP_K)
        final_time = perf_counter() - start

        for name, ranking, elapsed in zip(
            MODELS,
            [bm25, dense, hybrid, reranked, final],
            [bm25_time, dense_time, bm25_time + dense_time + fusion_time, bm25_time + dense_time + fusion_time + rerank_time, final_time]
        ):
            rankings[name][query_id] = ranking
            times[name].append(elapsed * 1000)

    np.save(index_dir / "query_embeddings.npy", np.array(query_embeddings))
    np.save(index_dir / "query_ids.npy", np.array(query_ids))

    for name, model_rankings in rankings.items():
        assert all(
            doc_id in qrels[query_id]
            for query_id, ranking in model_rankings.items()
            for doc_id in ranking[:10]
        ), f"Incomplete top-10 judgments: {name}"

    metrics = pd.DataFrame({name: evaluate(ranking, qrels) for name, ranking in rankings.items()}).T
    metrics = metrics.rename(columns={"MAP": "MAP@100", "MRR": "MRR@100"})
    metrics.index.name = "Model"
    metrics["Mean (ms)"] = [np.mean(times[name]) for name in metrics.index]
    metrics["Median (ms)"] = [np.median(times[name]) for name in metrics.index]
    metrics["P95 (ms)"] = [np.percentile(times[name], 95) for name in metrics.index]
    metrics.to_csv(OUTPUT_DIR / "metrics.csv")

    per_query = []
    coverage = []
    for name, model_rankings in rankings.items():
        rows = []
        for query_id, ranking in model_rankings.items():
            rows.extend({"query_id": query_id, "doc_id": doc_id, "rank": rank} for rank, doc_id in enumerate(ranking, start=1))
            per_query.append({
                "model": name, "query_id": query_id, "query": query_texts[query_id],
                "nDCG@10": ndcg_at_k(ranking, qrels[query_id]),
                "AP": average_precision(ranking, qrels[query_id]),
                "RR": reciprocal_rank(ranking, qrels[query_id])
            })
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / f"{MODELS[name]}_rankings.csv", index=False)
        judged = [doc_id in qrels[qid] for qid, ranking in model_rankings.items() for doc_id in ranking[:10]]
        coverage.append({"Model": name, "Top-10 coverage": np.mean(judged)})

    per_query = pd.DataFrame(per_query)
    per_query.to_csv(OUTPUT_DIR / "per_query_metrics.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(OUTPUT_DIR / "coverage.csv", index=False)

    paired = per_query.pivot(index="query_id", columns="model", values="nDCG@10")
    baseline = paired["BM25"].to_numpy()
    final = paired["Final"].to_numpy()
    observed, p_value = paired_randomization_test(baseline, final)
    lower, upper = paired_bootstrap_ci(baseline, final)
    pd.DataFrame([{
        "Metric": "nDCG@10", "Baseline": baseline.mean(), "Final": final.mean(),
        "Mean difference": observed,
        "Relative improvement (%)": observed / baseline.mean() * 100 if baseline.mean() else np.nan,
        "p-value": p_value, "CI lower": lower, "CI upper": upper,
        "Significant at 0.05": p_value < 0.05
    }]).to_csv(OUTPUT_DIR / "significance.csv", index=False)

    table = Table(title="Ranking results", header_style="bold cyan")
    table.add_column("Model")
    for column in metrics.columns:
        table.add_column(column, justify="right")
    for name, row in metrics.iterrows():
        table.add_row(name, *[f"{value:.4f}" for value in row.iloc[:3]], *[f"{value:.2f}" for value in row.iloc[3:]])
    console.print(table)
    console.print(f"Mean nDCG@10 improvement: {observed:+.4f} | p-value: {p_value:.5f}")
    console.print(f"95% bootstrap CI: [{lower:.4f}, {upper:.4f}]")
    if (coverage["Top-10 coverage"] < 1).any():
        console.print("[yellow]Some reproduced top-10 documents are unjudged. See coverage.csv.[/yellow]")
    console.print(f"[green]Results saved to {OUTPUT_DIR}[/green]")


if __name__ == "__main__":
    main()
