"""Sunday-night pipeline: four-week demand forecast and suggested trays.

Steps
1. Load data/bakery.db; leave out closure days and keyed-in rows; mark sold-out
   days as censored (demand >= cap).
2. Estimate how uncertain a 1-4 week forecast is (k for the trays): refit the model
   at the last four Sundays that are 28 days apart, forecast each following 28 days,
   and fit k to those forecasts (sold-out days as demand >= cap).
3. Fit the model on all history and forecast the holdout weeks.
4. Trays: for each row, the whole number of trays (at least 1) with the lowest
   expected mismatch cost under the forecast distribution.
5. Write submission.csv.

Usage: python -m src.pipeline [data/bakery.db] [submission.csv]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from . import data, model, trays

MODEL_KW = dict(trend=True)
N_K_WINDOWS = 4


def estimate_predictive_k(sales: pd.DataFrame, last_date: pd.Timestamp) -> float:
    ys, caps, cens, mus = [], [], [], []
    for i in range(1, N_K_WINDOWS + 1):
        origin = last_date - pd.Timedelta(days=28 * i)
        train = sales[sales["date"] <= origin]
        test = sales[(sales["date"] > origin) & (sales["date"] <= origin + pd.Timedelta(days=28))
                     & sales["use"]]
        m = model.DemandModel(**MODEL_KW).fit(train)
        ys.append(test["y"].to_numpy(float)); caps.append(test["cap"].to_numpy(float))
        cens.append(test["censored"].to_numpy(bool)); mus.append(m.predict(test))
        print(f"  k window from {origin.date()}: fitted", flush=True)
    return model.fit_k(np.concatenate(ys), np.concatenate(caps),
                       np.concatenate(cens), np.concatenate(mus))


def main(db_path: str = "data/bakery.db", out_path: str = "submission.csv") -> None:
    t0 = time.time()
    sales, holdout = data.load(db_path)
    print("data:", data.summary(sales), flush=True)
    last = sales["date"].max()
    assert last.day_of_week == 6, "history should end on a Sunday"

    k_pred = estimate_predictive_k(sales, last)
    print(f"predictive k = {k_pred:.2f} ({time.time()-t0:.0f}s)", flush=True)

    m = model.DemandModel(**MODEL_KW).fit(sales)
    print(f"final model: {m.n_iter_} EM iterations, k_fit = {m.k:.2f}, "
          f"trend = {100*(np.exp(m.beta_)-1):+.2f}% per year", flush=True)

    mu = m.predict(holdout)
    tr = trays.optimal_trays(mu, k_pred, holdout["price_sgd"].to_numpy(),
                             holdout["unit_cost_sgd"].to_numpy())
    sub = pd.DataFrame({
        "date": holdout["date"].dt.strftime("%Y-%m-%d"),
        "outlet_id": holdout["outlet_id"],
        "item_id": holdout["item_id"],
        "predicted_demand": np.round(mu, 3),
        "trays": tr.astype(int),
    })
    assert len(sub) == len(holdout) and sub.notna().all().all() and (sub["trays"] >= 1).all()
    sub.to_csv(out_path, index=False)
    print(f"wrote {out_path}: {len(sub)} rows, demand {mu.sum():,.0f} pieces, "
          f"{tr.sum():,} trays ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main(*sys.argv[1:])
