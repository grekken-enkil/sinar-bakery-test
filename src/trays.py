"""Turn the demand forecast into trays.

For each outlet, item and day, pick the whole number of trays (at least 1) with the
lowest expected mismatch cost under the forecast's negative binomial distribution:

    cost(T) = margin x E[demand above 12T] + unit cost x E[pieces left from 12T]

This is the newsvendor rule (cover demand with probability about margin / price),
applied exactly to 12-piece trays rather than rounding a quantile.
"""
import numpy as np
from scipy import stats


def expected_min(mu: np.ndarray, k: float, n_pieces: int) -> np.ndarray:
    """Matrix E[min(D, C)] for C = 0..n_pieces, one row per forecast."""
    p = (k / (k + mu))[:, None]
    x = np.arange(n_pieces)[None, :]
    sf = stats.nbinom.sf(x, k, p)  # P(D > x)
    out = np.zeros((len(mu), n_pieces + 1))
    out[:, 1:] = np.cumsum(sf, axis=1)
    return out


def optimal_trays(mu, k, price, unit_cost, chunk: int = 4000) -> np.ndarray:
    mu = np.asarray(mu, float)
    margin = np.asarray(price, float) - np.asarray(unit_cost, float)
    unit_cost = np.asarray(unit_cost, float)
    max_t = int(np.ceil(stats.nbinom.ppf(0.9999, k, k / (k + mu.max())) / 12)) + 2
    trays = np.empty(len(mu), dtype=int)
    T = np.arange(1, max_t + 1)
    for s in range(0, len(mu), chunk):
        sl = slice(s, s + chunk)
        em = expected_min(mu[sl], k, 12 * max_t)[:, 12 * T]
        cost = (margin[sl, None] * (mu[sl, None] - em)
                + unit_cost[sl, None] * (12 * T[None, :] - em))
        trays[sl] = T[np.argmin(cost, axis=1)]
    return trays
