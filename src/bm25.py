import math
import numpy as np

from collections import Counter, defaultdict
from src.preprocessing import tokenize


def build_index(docs, tokenizer=tokenize):
    N = len(docs)

    tokens = {doc_id: tokenizer(text) for doc_id, text in docs.items()}

    tf = {doc_id: Counter(doc_tokens) for doc_id, doc_tokens in tokens.items()}
    lengths = {doc_id: len(doc_tokens) for doc_id, doc_tokens in tokens.items()}

    average_length = np.mean(list(lengths.values()))

    index_postings = defaultdict(dict)

    for doc_id, frequencies in tf.items():
        for term, freq in frequencies.items():
            index_postings[term][doc_id] = freq

    index_df = {term: len(documents) for term, documents in index_postings.items()}

    index_idf = {term: math.log(1 + (N - freq + 0.5) / (freq + 0.5)) for term, freq in index_df.items()}

    return {
        "postings": index_postings,
        "df": index_df,
        "idf": index_idf,
        "doc_len": lengths,
        "avgdl": average_length
    }


def bm25_with_tokenizer(query, tokenizer, index, k1=1.5, b=0.75):
    scores = defaultdict(float)

    for term in sorted(set(tokenizer(query))):
        if term not in index["postings"]:
            continue

        idf = index["idf"][term]

        for doc_id, tf in index["postings"][term].items():
            denominator = tf + k1 * (1 - b + b * index["doc_len"][doc_id] / index["avgdl"])

            scores[doc_id] += idf * tf * (k1 + 1) / denominator

    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))