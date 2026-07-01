import numpy as np
from numpy.random import Generator


def get_seed(rng: Generator = None):
    if rng is None:
        return get_seed(np.random.default_rng())
    return int(rng.integers(1_000_000))


def stochastic_round(x, rng: Generator):
    """Stochastically round value to the nearest integers."""
    n = int(x)
    # treat fractional part as probability
    frac_prob = x - n
    return n + (rng.random() < frac_prob)


# noinspection PyPep8Naming
def get_non_zero_stats(x):
    T, S, I = x.shape
    n_pairs = S * I

    nz_means = np.zeros(n_pairs)
    nz_counts = np.zeros(n_pairs)

    # flatten pairs and transpose for easier indexing
    a = x.reshape(-1, n_pairs).T
    for j in range(n_pairs):
        ixs = np.flatnonzero(a[j])
        if len(ixs) == 0:
            continue
        nz_means[j] = a[j][ixs].mean()
        nz_counts[j] = len(ixs)

    nz_means = nz_means.reshape(S, I)
    nz_counts = nz_counts.reshape(S, I).astype(np.int32)
    return nz_means, nz_counts
