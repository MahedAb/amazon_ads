from __future__ import annotations

"""
Amazon Ads training utilities for the Bayesian AdComB prototype.

This file is designed to sit alongside your existing implementation. It does four jobs:

1) validates and reshapes Amazon keyword-day data,
2) builds KeywordState objects from historical logs,
3) warm-starts the model using both fixed-bid and exploratory bid-change data,
4) runs a backtest loop on historical data.

Important notes
---------------
This is a *practical adaptation* of the Majima et al. (2024) method, not an exact
replication of every modelling choice in the paper. In particular:

- it uses the paper's likelihood-3 structure conceptually,
- it keeps the paper's sequential update / exploration / optimisation pipeline,
- it uses your existing KeywordState / BayesianAdComB classes,
- it does not implement the paper's full prior-B / WAIC model-selection workflow.

Expected input schema
---------------------
CSV with one row per keyword per day. Required columns:
    date, keyword, bid, impressions, clicks, conversions, cost

Optional columns:
    sales, campaign, match_type

The fixed-bid historical period and the experimental varying-bid period can be passed
as separate CSV files or already-concatenated dataframes.
"""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Simple local protocol matching your current implementation
# -----------------------------------------------------------------------------


class KeywordStateProtocol:
    name: str
    bid_grid: List[float]
    history: List[dict]

    def observe(self, bid: float, imp: int, click: int, cv: int, cost: float):
        raise NotImplementedError


class BayesianAdComBProtocol:
    def decide(self) -> Dict[str, float]:
        raise NotImplementedError

    def observe(self, results: dict):
        raise NotImplementedError


# -----------------------------------------------------------------------------
# Data preparation
# -----------------------------------------------------------------------------


REQUIRED_COLUMNS = {
    "date",
    "keyword",
    "bid",
    "impressions",
    "clicks",
    "conversions",
    "cost",
}


@dataclass
class PreparedAmazonData:
    all_data: pd.DataFrame
    fixed_data: pd.DataFrame
    experimental_data: pd.DataFrame



def _validate_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")



def _clean_amazon_df(df: pd.DataFrame) -> pd.DataFrame:
    _validate_columns(df)
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.date
    out["keyword"] = out["keyword"].astype(str)

    numeric_cols = ["bid", "impressions", "clicks", "conversions", "cost"]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    if "sales" in out.columns:
        out["sales"] = pd.to_numeric(out["sales"], errors="coerce")

    out = out.dropna(subset=["date", "keyword", "bid", "impressions", "clicks", "conversions", "cost"])

    out["bid"] = out["bid"].clip(lower=1e-6)
    out["impressions"] = out["impressions"].clip(lower=0).round().astype(int)
    out["clicks"] = out[["clicks", "impressions"]].min(axis=1).clip(lower=0).round().astype(int)
    out["conversions"] = out[["conversions", "clicks"]].min(axis=1).clip(lower=0).round().astype(int)
    out["cost"] = out["cost"].clip(lower=0.0)

    out = out.sort_values(["date", "keyword"]).reset_index(drop=True)
    return out



def prepare_amazon_data(
    fixed_df: pd.DataFrame,
    experimental_df: Optional[pd.DataFrame] = None,
) -> PreparedAmazonData:
    fixed_clean = _clean_amazon_df(fixed_df)
    if experimental_df is None:
        experimental_clean = fixed_clean.iloc[0:0].copy()
        all_data = fixed_clean.copy()
    else:
        experimental_clean = _clean_amazon_df(experimental_df)
        all_data = pd.concat([fixed_clean, experimental_clean], ignore_index=True)
        all_data = all_data.sort_values(["date", "keyword"]).reset_index(drop=True)

    return PreparedAmazonData(
        all_data=all_data,
        fixed_data=fixed_clean,
        experimental_data=experimental_clean,
    )


# -----------------------------------------------------------------------------
# Bid grid construction
# -----------------------------------------------------------------------------



def make_bid_grid_for_keyword(
    keyword_df: pd.DataFrame,
    n_grid: int = 7,
    widen: float = 0.25,
) -> List[float]:
    bids = np.sort(keyword_df["bid"].unique())
    if len(bids) == 0:
        return [0.5, 1.0, 1.5]

    lo = float(np.min(bids))
    hi = float(np.max(bids))

    # If there was no exploration, create a local grid around the fixed bid.
    if np.isclose(lo, hi):
        centre = lo
        lo = max(1e-6, centre * (1.0 - widen))
        hi = max(lo + 1e-6, centre * (1.0 + widen))

    grid = np.linspace(lo, hi, n_grid)
    grid = np.unique(np.round(grid, 4))
    return [float(x) for x in grid]



def make_bid_grids(
    all_data: pd.DataFrame,
    n_grid: int = 7,
    widen: float = 0.25,
) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for keyword, g in all_data.groupby("keyword"):
        out[str(keyword)] = make_bid_grid_for_keyword(g, n_grid=n_grid, widen=widen)
    return out


# -----------------------------------------------------------------------------
# Warm-starting KeywordState objects from history
# -----------------------------------------------------------------------------


def warm_start_keywords(
    keyword_states: Sequence[KeywordStateProtocol],
    historical_df: pd.DataFrame,
) -> None:
    by_name = {kw.name: kw for kw in keyword_states}
    rows = historical_df.sort_values(["date", "keyword"]).to_dict("records")

    use_tqdm = False
    try:
        from tqdm import tqdm
        iterator = tqdm(rows, desc="Warm-start", unit="row")
        use_tqdm = True
    except ImportError:
        iterator = rows

    total = len(rows)
    for i, row in enumerate(iterator, start=1):
        kw = by_name.get(str(row["keyword"]))
        if kw is None:
            continue
        kw.observe(
            bid=float(row["bid"]),
            imp=int(row["impressions"]),
            click=int(row["clicks"]),
            cv=int(row["conversions"]),
            cost=float(row["cost"]),
        )

        if not use_tqdm and i % 100 == 0:
            print(f"Warm-start progress: {i}/{total}")


# -----------------------------------------------------------------------------
# Backtesting
# -----------------------------------------------------------------------------


@dataclass
class BacktestDayResult:
    date: object
    selected_bids: Dict[str, float]
    observed_cost: float
    observed_conversions: int
    observed_clicks: int
    budget_left: float



def _nearest_row_for_bid(day_df: pd.DataFrame, bid: float) -> Optional[pd.Series]:
    if day_df.empty:
        return None
    idx = (day_df["bid"] - bid).abs().idxmin()
    return day_df.loc[idx]



def run_historical_backtest(
    campaign: BayesianAdComBProtocol,
    replay_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Replays historical days against the campaign.

    For each date:
      - campaign.decide() chooses a bid per keyword,
      - the nearest observed row for that keyword/date is used as realised feedback,
      - campaign.observe() updates the posteriors.

    Shows progress during backtest.
    """
    replay_df = replay_df.sort_values(["date", "keyword"]).reset_index(drop=True)
    dates = list(pd.Series(replay_df["date"].unique()).sort_values())

    use_tqdm = False
    try:
        from tqdm import tqdm
        iterator = tqdm(dates, desc="Backtest", unit="day")
        use_tqdm = True
    except ImportError:
        iterator = dates

    outputs: List[BacktestDayResult] = []

    total_days = len(dates)
    for i, dt in enumerate(iterator, start=1):
        daily = replay_df.loc[replay_df["date"] == dt].copy()
        selected_bids = campaign.decide()

        realised = {}
        day_cost = 0.0
        day_conv = 0
        day_clicks = 0

        for kw_name, bid in selected_bids.items():
            kw_day = daily.loc[daily["keyword"] == kw_name]
            row = _nearest_row_for_bid(kw_day, bid)
            if row is None:
                continue
            realised[kw_name] = {
                "bid": float(bid),
                "imp": int(row["impressions"]),
                "click": int(row["clicks"]),
                "cv": int(row["conversions"]),
                "cost": float(row["cost"]),
            }
            day_cost += float(row["cost"])
            day_conv += int(row["conversions"])
            day_clicks += int(row["clicks"])

        campaign.observe(realised)
        budget_left = getattr(campaign, "remaining_budget", np.nan)
        outputs.append(
            BacktestDayResult(
                date=dt,
                selected_bids=selected_bids,
                observed_cost=day_cost,
                observed_conversions=day_conv,
                observed_clicks=day_clicks,
                budget_left=float(budget_left),
            )
        )

        if not use_tqdm and i % 5 == 0:
            print(f"Backtest progress: {i}/{total_days} days")

    return pd.DataFrame(
        {
            "date": [x.date for x in outputs],
            "observed_cost": [x.observed_cost for x in outputs],
            "observed_conversions": [x.observed_conversions for x in outputs],
            "observed_clicks": [x.observed_clicks for x in outputs],
            "budget_left": [x.budget_left for x in outputs],
            "selected_bids": [x.selected_bids for x in outputs],
        }
    )


# -----------------------------------------------------------------------------
# Diagnostics
# -----------------------------------------------------------------------------



def keyword_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("keyword", as_index=False)
        .agg(
            n_days=("date", "nunique"),
            mean_bid=("bid", "mean"),
            bid_std=("bid", "std"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            cost=("cost", "sum"),
        )
    )
    grouped["ctr"] = grouped["clicks"] / grouped["impressions"].clip(lower=1)
    grouped["cvr"] = grouped["conversions"] / grouped["clicks"].clip(lower=1)
    grouped["cpc"] = grouped["cost"] / grouped["clicks"].clip(lower=1)
    return grouped.sort_values("keyword").reset_index(drop=True)



def exploration_diagnostics(experimental_df: pd.DataFrame) -> pd.DataFrame:
    if experimental_df.empty:
        return pd.DataFrame(columns=["keyword", "n_rows", "n_unique_bids", "min_bid", "max_bid"])

    out = (
        experimental_df.groupby("keyword", as_index=False)
        .agg(
            n_rows=("date", "size"),
            n_unique_bids=("bid", "nunique"),
            min_bid=("bid", "min"),
            max_bid=("bid", "max"),
        )
        .sort_values("n_unique_bids", ascending=False)
        .reset_index(drop=True)
    )
    return out


# -----------------------------------------------------------------------------
# Example workflow helpers
# -----------------------------------------------------------------------------



def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)



def print_training_readiness_report(prepared: PreparedAmazonData) -> None:
    print("=" * 72)
    print("Amazon data readiness report")
    print("=" * 72)
    print("All data:")
    print(keyword_summary_table(prepared.all_data).to_string(index=False))
    print()
    print("Experimental exploration coverage:")
    diag = exploration_diagnostics(prepared.experimental_data)
    if diag.empty:
        print("  No separate experimental data supplied.")
    else:
        print(diag.to_string(index=False))
    print("=" * 72)


if __name__ == "__main__":
    print(
        "This module provides data preparation and backtesting utilities. "
        "Import it from your main training script."
    )
