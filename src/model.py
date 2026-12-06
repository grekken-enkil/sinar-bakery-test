"""Censored negative binomial demand model.

Average demand is a product of effects (a log-linear regression on categorical
factors):

    mu = level[outlet, item] x weekday[location_type, day of week]
         x school_holiday[location_type, school_holiday, weekend]
         x public_holiday[location_type, public_holiday] x promo[promo]

Each effect is learned from every row that shares it, so for example the promo
effect comes from all past promo weeks and applies to an item never promoted before.

Demand around that average is negative binomial: variance = mu + mu^2 / k.

Sold-out days only say demand >= cap. The fit uses EM:
  E-step: on sold-out days, replace sales by E[demand | demand >= cap] under the
          current model;
  M-step: refit the effects to the completed data (Poisson score equations, which
          for categorical factors reduce to matching weighted totals per level, fitted
          by iterative proportional scaling).
k is re-estimated by maximum likelihood, with sold-out days entering as P(D >= cap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats

DEFAULT_FACTORS: list[tuple[str, ...]] = [
    ("outlet_id", "item_id"),
    ("location_type", "dow"),
    ("location_type", "school_holiday", "weekend"),
    ("location_type", "public_holiday"),
    ("promo",),
]


def _keys(df: pd.DataFrame, cols: tuple[str, ...]) -> pd.Series:
    if len(cols) == 1:
        return df[cols[0]].astype(str)
    out = df[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + "|" + df[c].astype(str)
    return out


def cond_mean_above(mu: np.ndarray, k: float, c: np.ndarray) -> np.ndarray:
    """E[D | D >= c] for D ~ NB(mean mu, size k).

    Uses d * pmf_k(d) = mu * pmf_{k+1}(d - 1), so E[D 1(D>=c)] = mu * P(D' >= c - 1)
    with D' ~ NB(k + 1, same p).
    """
    p = k / (k + mu)
    log_num = stats.nbinom.logsf(c - 2, k + 1, p)
    log_den = stats.nbinom.logsf(c - 1, k, p)
    out = mu * np.exp(log_num - log_den)
    out = np.where(np.isfinite(out), out, c)
    return np.maximum(out, c)


def censored_nb_loglik(y, cap, cens, mu, k) -> float:
    p = k / (k + mu)
    ll_obs = stats.nbinom.logpmf(y[~cens], k, p[~cens]).sum()
    ll_cens = stats.nbinom.logsf(cap[cens] - 1, k, p[cens]).sum()
    return float(ll_obs + ll_cens)


def fit_k(y, cap, cens, mu, bounds=(1.0, 2000.0)) -> float:
    """Maximum-likelihood k for given means, sold-out rows as P(D >= cap)."""
    y = np.asarray(y, float); cap = np.asarray(cap, float)
    cens = np.asarray(cens, bool); mu = np.asarray(mu, float)
    res = optimize.minimize_scalar(
        lambda lk: -censored_nb_loglik(y, cap, cens, mu, np.exp(lk)),
        bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded",
        options={"xatol": 1e-3},
    )
    return float(np.exp(res.x))


class DemandModel:
    def __init__(self, factors=None, halflife_weeks: float | None = None,
                 weight_all: bool = False, trend: bool = False,
                 k_init: float = 30.0, max_iter: int = 300, tol: float = 1e-7,
                 k_every: int = 10):
        self.factors = list(factors or DEFAULT_FACTORS)
        self.halflife_weeks = halflife_weeks  # recency weight (outlet-item level, or all if weight_all)
        self.weight_all = weight_all
        self.trend = trend  # common growth rate per year, log-linear in time
        self.beta_ = 0.0
        self.k = k_init
        self.max_iter = max_iter
        self.tol = tol
        self.k_every = k_every

    def fit(self, df: pd.DataFrame) -> "DemandModel":
        d = df[df["use"]]
        y = d["y"].to_numpy(float)
        cap = d["cap"].to_numpy(float)
        cens = d["censored"].to_numpy(bool)
        self.levels_, codes = [], []
        for f in self.factors:
            idx, uniq = pd.factorize(_keys(d, f))
            self.levels_.append(pd.Index(uniq))
            codes.append(idx)
        self.log_eff_ = [np.zeros(len(l)) for l in self.levels_]

        w_level = np.ones(len(d))
        if self.halflife_weeks:
            age_days = (d["date"].max() - d["date"]).dt.days.to_numpy()
            w_level = 0.5 ** (age_days / (7.0 * self.halflife_weeks))
        weights = [w_level if (j == 0 or self.weight_all) else np.ones(len(d))
                   for j in range(len(self.factors))]
        self.train_end_ = d["date"].max()
        t = ((d["date"] - self.train_end_).dt.days / 365.25).to_numpy()
        tc = t - t.mean()

        mu = np.full(len(d), y.mean())
        self.log_eff_[0][:] = np.log(y.mean())
        self.beta_ = 0.0
        for it in range(self.max_iter):
            ystar = y.copy()
            ystar[cens] = cond_mean_above(mu[cens], self.k, cap[cens])
            old = mu.copy()
            for _ in range(2):
                for j, (c, w) in enumerate(zip(codes, weights)):
                    num = np.bincount(c, w * ystar, len(self.levels_[j]))
                    den = np.bincount(c, w * mu, len(self.levels_[j]))
                    r = np.where(den > 0, num / np.maximum(den, 1e-300), 1.0)
                    self.log_eff_[j] += np.log(r)
                    mu *= r[c]
                if self.trend:
                    step = np.sum(tc * (ystar - mu)) / np.sum(tc * tc * mu)
                    self.beta_ += step
                    mu *= np.exp(step * t)
            if (it + 1) % self.k_every == 0:
                self.k = fit_k(y, cap, cens, mu)
            change = np.max(np.abs(mu - old) / old)
            if change < self.tol and (it + 1) >= self.k_every:
                break
        self.k = fit_k(y, cap, cens, mu)
        self.n_iter_ = it + 1
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        t = ((pd.to_datetime(df["date"]) - self.train_end_).dt.days / 365.25).to_numpy()
        log_mu = self.beta_ * t
        for f, levels, eff in zip(self.factors, self.levels_, self.log_eff_):
            idx = levels.get_indexer(_keys(df, f))
            log_mu += np.where(idx >= 0, eff[np.maximum(idx, 0)], 0.0)
        return np.exp(log_mu)

    def effects(self, j: int) -> pd.Series:
        """Effect of factor j as multipliers (for reading and the report)."""
        e = pd.Series(np.exp(self.log_eff_[j]), index=self.levels_[j])
        return e.sort_index()
