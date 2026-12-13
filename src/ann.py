import numpy as np

from sklearn.cluster import KMeans

SEED = 20260605


def exact_topk(q, X, k=10):
    scores = X @ q

    return np.argsort(-scores, kind="stable")[:k]


def recall_at_k(ann, exact):
    return len(set(ann) & set(exact)) / len(exact)


def build_ivf(X, nlist=None):
    if nlist is None:
        nlist = round(np.sqrt(len(X)))

    kmeans = KMeans(n_clusters=nlist, random_state=SEED, n_init=10)

    labels = kmeans.fit_predict(X)
    centroids = kmeans.cluster_centers_

    inverted_lists = [np.where(labels == i)[0] for i in range(nlist)]

    return centroids, inverted_lists


def ivf_candidates(q, centroids, inverted_lists, nprobe):
    distances = np.sum((centroids - q) ** 2, axis=1)

    nearest = np.argsort(distances, kind="stable")[:nprobe]

    return np.sort(np.concatenate([inverted_lists[i] for i in nearest]))


def ivf_search(q, X, centroids, inverted_lists, nprobe, k=10):
    candidates = ivf_candidates(q, centroids, inverted_lists, nprobe)

    scores = X[candidates] @ q

    top = candidates[np.argsort(-scores, kind="stable")[:k]]

    return top, len(candidates) / len(X)


def lloyd(data, k, max_iter=100, tol=1e-4):
    rng = np.random.default_rng(SEED)

    centers = data[rng.choice(len(data), k, replace=False)].copy()

    history = []

    for _ in range(max_iter):
        distances = np.sum(data ** 2, axis=1)[:, None] + np.sum(centers ** 2, axis=1)[None, :] - 2 * data @ centers.T

        codes = np.argmin(distances, axis=1)

        inertia = np.sum((data - centers[codes]) ** 2)

        history.append(inertia)

        if (len(history) > 1 and abs(history[-2] - history[-1]) <= tol * history[-2]):
            break

        for j in range(k):
            mask = codes == j

            if mask.any():
                centers[j] = data[mask].mean(axis=0)

    distances = np.sum(data ** 2, axis=1)[:, None] + np.sum(centers ** 2, axis=1)[None, :] - 2 * data @ centers.T

    codes = np.argmin(distances, axis=1)

    return centers, codes, history


def train_pq(X, m, k):
    subspaces = np.split(X, m, axis=1)

    codebooks = []
    codes = []
    histories = []

    for subspace in subspaces:
        centers, labels_pq, history = lloyd(subspace, k)

        codebooks.append(centers)
        codes.append(labels_pq)
        histories.append(history)

    return (np.array(codebooks), np.array(codes).T.astype(np.uint8), histories)


def adc_table(q, codebooks):
    m = len(codebooks)

    q_parts = q.reshape(m, -1)

    return np.sum((codebooks - q_parts[:, None, :]) ** 2, axis=2)


def adc_distances(q, codebooks, codes):
    table = adc_table(q, codebooks)

    return table[np.arange(len(codebooks)), codes].sum(axis=1)


def pq_search(q, codebooks, codes, top_k=10):
    distances = adc_distances(q, codebooks, codes)

    return np.argsort(distances, kind="stable")[:top_k]


def exact_rerank(q, X, candidates, top_k=10):
    candidates = np.sort(candidates)

    scores = X[candidates] @ q

    return candidates[np.argsort(-scores, kind="stable")[:top_k]]


def pq_rerank(q, X, codebooks, codes, top_k=10, shortlist=100):
    candidates = pq_search(q, codebooks, codes, shortlist)

    return exact_rerank(q, X, candidates, top_k)


def ivf_pq_search(q, X, centroids, inverted_lists, nprobe, codebooks, codes, top_k=10, shortlist=100):
    candidates = ivf_candidates(q, centroids, inverted_lists, nprobe)

    distances = adc_distances(q, codebooks, codes[candidates])

    nearest = candidates[np.argsort(distances, kind="stable")[:shortlist]]

    top = exact_rerank(q, X, nearest, top_k)

    return top, len(candidates) / len(X)