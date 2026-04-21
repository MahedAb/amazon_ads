from __future__ import annotations

"""
Run the user's Bayesian AdComB implementation on the uploaded Amazon keyword export.

Required files in the same folder:
- bayesian_adcomb_core.py
- amazon_adcomb_training.py
- keyword_export_20260415_192556.csv

Usage:
    python run_amazon_adcomb_on_export.py
    python run_amazon_adcomb_on_export.py --show-table
    python run_amazon_adcomb_on_export.py --backtest-days 14
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd

from bayesian_adcomb_core import KeywordState, BayesianAdComB
from amazon_adcomb_training import (
    make_bid_grids,
    prepare_amazon_data,
    run_historical_backtest,
    warm_start_keywords,
)

CSV_PATH = Path("keyword_export_informative_200.csv")
DEFAULT_BACKTEST_DAYS = 21
DEFAULT_MAX_ROWS = 1000

COLUMN_MAP = {
    "Date": "date",
    "Keyword name": "keyword",
    "realBid": "bid",
    "Impressions": "impressions",
    "Clicks": "clicks",
    "Purchases30d": "conversions",
    "cost": "cost",
    "Sales30d": "sales",
    "Match type": "match_type",
    "Keyword id": "keyword_id",
    "Ad group name": "ad_group_name",
    "Ad group id": "ad_group_id",
}


def load_and_reshape_export(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})

    if "keyword" not in df.columns:
        raise ValueError("Expected a 'Keyword name' column in the CSV.")

    if "keyword_id" in df.columns:
        df["keyword"] = df["keyword"].astype(str) + " | id=" + df["keyword_id"].astype(str)
    else:
        df["keyword"] = df["keyword"].astype(str)

    needed = [
        "date",
        "keyword",
        "bid",
        "impressions",
        "clicks",
        "conversions",
        "cost",
    ]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after renaming: {missing}")

    optional = [
        c for c in ["sales", "match_type", "ad_group_name", "ad_group_id"]
        if c in df.columns
    ]
    return df[needed + optional].copy()


def compact_summary(df: pd.DataFrame, top_n: int = 10, show_table: bool = False) -> None:
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"])

    grouped = (
        x.groupby("keyword", as_index=False)
        .agg(
            n_days=("date", lambda s: s.dt.date.nunique()),
            bid_min=("bid", "min"),
            bid_max=("bid", "max"),
            n_unique_bids=("bid", "nunique"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            cost=("cost", "sum"),
        )
    )

    grouped["ctr"] = grouped["clicks"] / grouped["impressions"].clip(lower=1)
    grouped["cvr"] = grouped["conversions"] / grouped["clicks"].clip(lower=1)
    grouped["cpc"] = grouped["cost"] / grouped["clicks"].clip(lower=1)

    total_rows = len(x)
    n_keywords = grouped["keyword"].nunique()
    n_explored = int((grouped["n_unique_bids"] > 1).sum())
    date_min = x["date"].min().date()
    date_max = x["date"].max().date()

    print("=" * 72)
    print("Amazon data readiness summary")
    print("=" * 72)
    print(f"Rows:                     {total_rows}")
    print(f"Keywords:                 {n_keywords}")
    print(f"Date range:               {date_min} to {date_max}")
    print(f"Keywords with bid change: {n_explored}")
    print(f"Total impressions:        {int(grouped['impressions'].sum())}")
    print(f"Total clicks:             {int(grouped['clicks'].sum())}")
    print(f"Total conversions:        {int(grouped['conversions'].sum())}")
    print(f"Total cost:               {grouped['cost'].sum():.2f}")
    print()

    exploratory = grouped.loc[grouped["n_unique_bids"] > 1].copy()
    if exploratory.empty:
        print("Top exploratory keywords: none detected")
    else:
        exploratory = exploratory.sort_values(
            ["n_unique_bids", "impressions"],
            ascending=[False, False],
        )
        cols = [
            "keyword",
            "n_days",
            "n_unique_bids",
            "bid_min",
            "bid_max",
            "clicks",
            "conversions",
            "cost",
        ]
        print("Top exploratory keywords:")
        print(exploratory[cols].head(top_n).to_string(index=False))
    print("=" * 72)

    if show_table:
        print("Full keyword table:")
        cols = [
            "keyword",
            "n_days",
            "n_unique_bids",
            "bid_min",
            "bid_max",
            "impressions",
            "clicks",
            "conversions",
            "cost",
            "ctr",
            "cvr",
            "cpc",
        ]
        print(grouped[cols].sort_values("keyword").to_string(index=False))
        print("=" * 72)


def split_warmstart_and_backtest(df: pd.DataFrame, backtest_days: int):
    x = df.copy()
    x["date"] = pd.to_datetime(x["date"])
    unique_dates = sorted(x["date"].dt.date.unique())

    if len(unique_dates) <= backtest_days + 7:
        return x.copy(), x.iloc[0:0].copy()

    cutoff = unique_dates[-backtest_days]
    warm = x.loc[x["date"].dt.date < cutoff].copy()
    test = x.loc[x["date"].dt.date >= cutoff].copy()
    return warm, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--show-table",
        action="store_true",
        help="Print the full keyword summary table",
    )
    parser.add_argument(
        "--backtest-days",
        type=int,
        default=DEFAULT_BACKTEST_DAYS,
        help="Number of days to hold out for replay backtest",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help="Limit the number of most recent rows used from the CSV. Use 0 or a negative number for all rows.",
    )
    args = parser.parse_args()

    print("Loading Amazon export...")
    raw = load_and_reshape_export(CSV_PATH)

    if args.max_rows and args.max_rows > 0:
        raw = raw.copy()
        raw["date"] = pd.to_datetime(raw["date"])
        raw = raw.sort_values(["date", "keyword"]).tail(args.max_rows).reset_index(drop=True)
        print(f"Using only the most recent {len(raw)} rows due to --max-rows={args.max_rows}")

    prepared = prepare_amazon_data(raw)
    compact_summary(prepared.all_data, show_table=args.show_table)

    warm_df, backtest_df = split_warmstart_and_backtest(
        prepared.all_data,
        backtest_days=args.backtest_days,
    )

    print("Building bid grids...")
    bid_grids = make_bid_grids(prepared.all_data, n_grid=7, widen=0.30)
    keyword_names: List[str] = sorted(prepared.all_data["keyword"].unique())
    keywords = [KeywordState(name=kw, bid_grid=bid_grids[kw]) for kw in keyword_names]

    print(f"Created {len(keywords)} keyword states")
    print(f"Warm-start rows: {len(warm_df)}")
    print(f"Backtest rows:   {len(backtest_df)}")

    print("Warm-starting keyword models from history...")
    warm_start_keywords(keywords, warm_df)
    print("Warm-start complete")

    total_days = max(1, int(backtest_df["date"].nunique())) if not backtest_df.empty else 30
    total_budget = float(max(100.0, backtest_df["cost"].sum())) if not backtest_df.empty else 500.0

    campaign = BayesianAdComB(
        keywords=keywords,
        total_budget=total_budget,
        total_days=total_days,
        mode="PT",
        q_cv=70,
        q_cost=60,
        n_samples=3000,
    )

    print(f"Backtest days: {total_days}")
    print(f"Budget:        {total_budget:.2f}")

    if backtest_df.empty:
        print("No backtest split was created. Model has been warm-started and is ready to use.")
        return

    print("Running historical replay backtest...")
    backtest = run_historical_backtest(campaign, backtest_df)
    print("Backtest complete")
    print("-" * 72)
    print(f"Total replay cost:         {backtest['observed_cost'].sum():.2f}")
    print(f"Total replay clicks:       {int(backtest['observed_clicks'].sum())}")
    print(f"Total replay conversions:  {int(backtest['observed_conversions'].sum())}")
    print(f"Ending budget left:        {float(backtest['budget_left'].iloc[-1]):.2f}")
    print("-" * 72)
    print("Last 10 backtest days:")
    cols = ["date", "observed_cost", "observed_clicks", "observed_conversions", "budget_left"]
    print(backtest[cols].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
