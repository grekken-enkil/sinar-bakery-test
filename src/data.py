"""Load bakery.db and flag rows that do not show demand.

Data problems handled here (see report section 3):
- Closure days: the outlet sold nothing and received no trays. units_sold = 0 there
  does not mean zero demand, so these rows are left out of the fit.
- Keyed-in rows: totals typed in by hand. 30 of them sold more than was delivered
  (impossible). All 600 keyed-in rows are left out of the fit (decision recorded in
  the findings docs).
- Sold-out days: units_sold = 12 x trays_received means demand was at least that,
  not equal to it. These rows stay in, marked as censored, and the model treats them
  as "demand >= cap".
"""
import sqlite3

import numpy as np
import pandas as pd


def _add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    df["dow"] = df["date"].dt.day_of_week
    df["weekend"] = (df["dow"] >= 5).astype(int)
    return df


def load(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(db_path)
    try:
        sales = pd.read_sql("select * from sales", con)
        holdout = pd.read_sql("select * from holdout", con)
    finally:
        con.close()
    sales = _add_calendar(sales)
    holdout = _add_calendar(holdout)

    sales["cap"] = 12 * sales["trays_received"]
    outlet_day_sales = sales.groupby(["outlet_id", "date"])["units_sold"].transform("sum")
    sales["closure"] = (outlet_day_sales == 0) & (sales["trays_received"] == 0)
    sales["keyed"] = sales["keyed_in"] == 1
    sales["use"] = ~sales["closure"] & ~sales["keyed"]
    sales["censored"] = sales["use"] & (sales["units_sold"] >= sales["cap"])
    sales["y"] = sales["units_sold"].astype(float)
    return sales, holdout


def summary(sales: pd.DataFrame) -> dict:
    return {
        "rows": len(sales),
        "closure_rows": int(sales["closure"].sum()),
        "keyed_in_rows": int(sales["keyed"].sum()),
        "rows_used": int(sales["use"].sum()),
        "censored_share_of_used": float(sales.loc[sales["use"], "censored"].mean()),
        "over_supply_rows": int((sales["units_sold"] > sales["cap"]).sum()),
    }
