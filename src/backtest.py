"""Backtest the pipeline the way it runs: train up to a Sunday, forecast the next 28 days.

Scores per window:
- Forecast: WAPE = sum|forecast - demand| / sum demand, bias = sum(forecast - demand) / sum demand.
- Trays: mismatch cost in SGD = margin x pieces short + unit cost x pieces left.
- Benchmarks: the supervisors' actual trays; a simple forecast (average of the last 8
  same-weekday sales before the Sunday).

Demand is known exactly on days that did not sell out. On sold-out days only
demand >= cap is known; there the scores use the conditional distribution
D | D >= cap from a reference model fitted to all history (stated in the report).

A check with no imputation at all: under the trays actually delivered, the model
predicts sales E[min(D, cap)] and sell-out P(D >= cap); both are compared with what
the registers recorded.

Usage: python -m src.backtest data/bakery.db [variant ...]   (chosen model: trend)
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from . import data, model, trays

ORIGINS = pd.to_datetime([
    "2026-01-18", "2026-02-15", "2026-03-15", "2026-04-12",
    "2026-05-10", "2026-06-07", "2026-07-05", "2026-08-02",
])
GRID = np.arange(0, 451)
OUT = "backtest_out"  # results folder (add to .gitignore if not wanted in the repo)

VARIANTS = {
    "base": dict(),
    "hl8": dict(halflife_weeks=8),
    "hl16": dict(halflife_weeks=16),
    "hl26": dict(halflife_weeks=26),
    "trend": dict(trend=True),
    "all_hl26": dict(halflife_weeks=26, weight_all=True),
    "all_hl13": dict(halflife_weeks=13, weight_all=True),
    "trend_item_dow": dict(trend=True, factors=[
        ("outlet_id", "item_id"), ("location_type", "item_id", "dow"),
        ("location_type", "school_holiday", "weekend"),
        ("location_type", "public_holiday"), ("promo",)]),
    "trend_promo_loc_we": dict(trend=True, factors=[
        ("outlet_id", "item_id"), ("location_type", "dow"),
        ("location_type", "school_holiday", "weekend"),
        ("location_type", "public_holiday"), ("promo", "location_type", "weekend")]),
    "item_dow": dict(factors=[("outlet_id", "item_id"), ("location_type", "item_id", "dow"),
                              ("location_type", "school_holiday", "weekend"),
                              ("location_type", "public_holiday"), ("promo",)]),
    "promo_loc_we": dict(factors=[("outlet_id", "item_id"), ("location_type", "dow"),
                                  ("location_type", "school_holiday", "weekend"),
                                  ("location_type", "public_holiday"),
                                  ("promo", "location_type", "weekend")]),
}


def conditional_moments(mu_ref, k_ref, cap, f, C):
    """For sold-out rows: E[D], E|f-D|, E[(D-C)+], E[(C-D)+] given D >= cap."""
    p = (k_ref / (k_ref + mu_ref))[:, None]
    pmf = stats.nbinom.pmf(GRID[None, :], k_ref, p)
    pmf = np.where(GRID[None, :] >= cap[:, None], pmf, 0.0)
    pmf /= pmf.sum(1, keepdims=True)
    g = GRID[None, :]
    ed = (pmf * g).sum(1)
    eabs = (pmf * np.abs(f[:, None] - g)).sum(1)
    short = (pmf * np.maximum(g - C[:, None], 0)).sum(1)
    left = (pmf * np.maximum(C[:, None] - g, 0)).sum(1)
    return ed, eabs, short, left


def row_scores(t: pd.DataFrame, f, C, mu_ref, k_ref):
    """Per-row expected demand, |error|, signed error, pieces short and left for trays C."""
    y = t["y"].to_numpy(float); cap = t["cap"].to_numpy(float)
    cens = t["censored"].to_numpy(bool)
    ed = y.copy(); eabs = np.abs(f - y); short = np.maximum(y - C, 0); left = np.maximum(C - y, 0)
    if cens.any():
        a, b, c, d = conditional_moments(mu_ref[cens], k_ref, cap[cens], f[cens], C[cens])
        ed[cens], eabs[cens], short[cens], left[cens] = a, b, c, d
    return ed, eabs, f - ed, short, left


def naive_forecast(train: pd.DataFrame, test: pd.DataFrame, weeks: int = 8) -> np.ndarray:
    tr = train[train["use"] & (train["promo"] == 0)]
    tr = tr[tr["date"] > tr["date"].max() - pd.Timedelta(days=7 * weeks)]
    avg = tr.groupby(["outlet_id", "item_id", "dow"])["y"].mean()
    idx = pd.MultiIndex.from_frame(test[["outlet_id", "item_id", "dow"]])
    return avg.reindex(idx).to_numpy()


def run(db_path: str, variants: list[str]):
    sales, _ = data.load(db_path)
    t0 = time.time()
    ref = model.DemandModel().fit(sales)
    print(f"reference model on all history: k = {ref.k:.1f} ({time.time()-t0:.0f}s)")

    results = {}
    for v in variants:
        rows = []
        for o in ORIGINS:
            train = sales[sales["date"] <= o]
            test = sales[(sales["date"] > o) & (sales["date"] <= o + pd.Timedelta(days=28))
                         & sales["use"]].copy()
            m = model.DemandModel(**VARIANTS[v]).fit(train)
            test["origin"] = o
            test["mu"] = m.predict(test)
            test["mu_ref"] = ref.predict(test)
            test["naive"] = naive_forecast(train, test)
            test["k_fit"] = m.k
            rows.append(test)
            print(f"  [{v}] origin {o.date()} fitted, k_fit {m.k:.1f}")
        bt = pd.concat(rows)
        results[v] = score(bt, ref.k, v)
    return results


def score(bt: pd.DataFrame, k_ref: float, label: str) -> pd.DataFrame:
    y = bt["y"].to_numpy(float); cap = bt["cap"].to_numpy(float)
    cens = bt["censored"].to_numpy(bool); mu = bt["mu"].to_numpy(float)
    mu_ref = bt["mu_ref"].to_numpy(float)

    # predictive k for trays, leave-one-origin-out (never uses the window it is scored on)
    k_pred = {}
    for o in ORIGINS:
        oth = (bt["origin"] != o).to_numpy()
        k_pred[o] = model.fit_k(y[oth], cap[oth], cens[oth], mu[oth])
    bt = bt.assign(k_pred=bt["origin"].map(k_pred))
    k_all = model.fit_k(y, cap, cens, mu)
    os.makedirs(OUT, exist_ok=True)
    bt.to_pickle(os.path.join(OUT, f"rows_{label}.pkl"))
    print(f"[{label}] predictive k on all backtest rows: {k_all:.1f}; by window (LOO): "
          + ", ".join(f"{v:.1f}" for v in k_pred.values()))

    out = []
    for o, g in bt.groupby("origin"):
        kp = g["k_pred"].iloc[0]
        f = g["mu"].to_numpy(); mr = g["mu_ref"].to_numpy()
        T = trays.optimal_trays(f, kp, g["price_sgd"].to_numpy(), g["unit_cost_sgd"].to_numpy())
        margin = (g["price_sgd"] - g["unit_cost_sgd"]).to_numpy(); uc = g["unit_cost_sgd"].to_numpy()
        ed, eabs, err, sh, lf = row_scores(g, f, 12.0 * T, mr, k_ref)
        _, _, _, sh0, lf0 = row_scores(g, f, g["cap"].to_numpy(float), mr, k_ref)
        nv = g["naive"].to_numpy(); has_nv = np.isfinite(nv)
        _, eabs_n, err_n, _, _ = row_scores(g, np.where(has_nv, nv, f), 12.0 * T, mr, k_ref)
        # no-imputation check under the trays actually delivered
        p = kp / (kp + f)
        p_so = stats.nbinom.sf(g["cap"].to_numpy() - 1, kp, p)
        em = trays.expected_min(f, kp, int(g["cap"].max()))
        pred_sales = em[np.arange(len(g)), g["cap"].to_numpy().astype(int)]
        promo = g["promo"].to_numpy() == 1
        out.append(dict(
            origin=o.date(), rows=len(g),
            wape=eabs.sum() / ed.sum(), bias=err.sum() / ed.sum(),
            naive_wape=eabs_n[has_nv].sum() / ed[has_nv].sum(),
            naive_bias=err_n[has_nv].sum() / ed[has_nv].sum(),
            cost_model=(margin * sh + uc * lf).sum(), cost_supervisors=(margin * sh0 + uc * lf0).sum(),
            short_model=sh.sum(), left_model=lf.sum(), short_sup=sh0.sum(), left_sup=lf0.sum(),
            trays_model=T.sum(), trays_sup=g["trays_received"].sum(),
            sales_actual=y.sum() if False else g["y"].sum(), sales_pred=pred_sales.sum(),
            soldout_actual=g["censored"].mean(), soldout_pred=p_so.mean(),
            promo_rows=int(promo.sum()),
            promo_sales_actual=g.loc[promo, "y"].sum(), promo_sales_pred=pred_sales[promo].sum(),
            promo_so_actual=g.loc[promo, "censored"].mean() if promo.any() else np.nan,
            promo_so_pred=p_so[promo].mean() if promo.any() else np.nan,
            promo_wape=(eabs[promo].sum() / ed[promo].sum()) if promo.any() else np.nan,
            promo_bias=(err[promo].sum() / ed[promo].sum()) if promo.any() else np.nan,
        ))
    res = pd.DataFrame(out)
    tot = res[["rows", "cost_model", "cost_supervisors"]].sum()
    print(f"[{label}] mean WAPE {res.wape.mean():.4f} (naive {res.naive_wape.mean():.4f}); "
          f"bias {res.bias.mean():+.4f}; cost model {tot.cost_model:,.0f} vs supervisors "
          f"{tot.cost_supervisors:,.0f} SGD over {len(res)} windows")
    return res


if __name__ == "__main__":
    db = sys.argv[1]
    vs = sys.argv[2:] or ["base"]
    res = run(db, vs)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for v, r in res.items():
        print(f"\n=== {v} ===")
        print(r.round(4).to_string(index=False))
        r.to_csv(os.path.join(OUT, f"windows_{v}.csv"), index=False)
