import numpy as np


def cluster_bootstrap(y, pred, clusters, strata=None, draws=2000, seed=0):
    """Accuracy with a bootstrap that resamples clusters (source groups or patients), within strata if given."""
    u, gi = np.unique(clusters, return_inverse=True)
    correct = np.bincount(gi, weights=(y == pred).astype(float), minlength=len(u))
    count = np.bincount(gi, minlength=len(u)).astype(float)
    st = np.zeros(len(u), int) if strata is None else np.array([strata[gi == k][0] for k in range(len(u))])
    rng = np.random.default_rng(seed)
    w = np.zeros((draws, len(u)))
    for s in np.unique(st):
        j = np.where(st == s)[0]
        w[:, j] = rng.multinomial(len(j), np.ones(len(j)) / len(j), draws)
    acc = (w @ correct) / (w @ count)
    return float(correct.sum() / count.sum()), np.percentile(acc, [2.5, 97.5])
