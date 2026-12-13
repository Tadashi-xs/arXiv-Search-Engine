import numpy as np

SEED = 20260605


def paired_randomization_test(baseline, final, n_trials=10000, seed=SEED):
    baseline = np.asarray(baseline, dtype=float)
    final = np.asarray(final, dtype=float)

    differences = final - baseline
    observed = differences.mean()

    rng = np.random.default_rng(seed)

    signs = rng.choice([-1, 1], size=(n_trials, len(differences)))

    randomized = (signs * differences).mean(axis=1)

    p_value = (np.sum(np.abs(randomized) >= abs(observed)) + 1) / (n_trials + 1)

    return observed, p_value


def paired_bootstrap_ci(baseline, final, n_trials=10000, confidence=0.95, seed=SEED):
    baseline = np.asarray(baseline, dtype=float)
    final = np.asarray(final, dtype=float)

    differences = final - baseline

    rng = np.random.default_rng(seed)

    indices = rng.integers(0, len(differences), size=(n_trials, len(differences)))

    means = differences[indices].mean(axis=1)

    alpha = 1 - confidence

    return np.quantile(means, [alpha / 2, 1 - alpha / 2])