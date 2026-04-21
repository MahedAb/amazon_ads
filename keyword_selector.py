from __future__ import annotations

"""
Select the most informative subset of rows from the Amazon keyword export.

Selection strategy
------------------
1) Group by keyword entity (keyword name + keyword id if available).
2) Score keywords by:
   - number of unique bid values (descending)
   - number of unique days (descending)
   - clicks (descending)
   - conversions (descending)
   - impressions (descending)
3) Take keywords in that order until the selected rows would exceed `max_rows`.
4) If the next keyword would overflow the limit, take only that keyword's most
   informative rows, ranked by:
   - whether the row's bid is rare within the keyword (rarer bids first)
   - higher clicks
   - higher conversions
   - higher impressions
   - higher cost
   - more recent date

This is designed for quick experiments where you want a smaller but more useful
subset than simply taking the most recent N rows.

Usage
-----
python select_informative_amazon_subset.py \
    --input keyword_export_20260415_192556.csv \
    --output keyword_export_informative_500.csv \
    --max-rows 500
"""

import argparse
from pathlib import Path
from typing import List

import pandas as pd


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


def load_and_normalise(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})

    required = ["date", "keyword", "bid", "impressions", "clicks", "conversions", "cost"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after renaming: {missing}")

    if "keyword_id" in df.columns:
        df["keyword_entity"] = df["keyword"].astype(str) + " | id=" + df["keyword_id"].astype(str)
    else:
        df["keyword_entity"] = df["keyword"].astype(str)

    df["date"] = pd.to_datetime(df["date"])
    for c in ["bid", "impressions", "clicks", "conversions", "cost"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required).reset_index(drop=True)

    df["impressions"] = df["impressions"].clip(lower=0).round().astype(int)
    df["clicks"] = df[["clicks", "impressions"]].min(axis=1).clip(lower=0).round().astype(int)
    df["conversions"] = df[["conversions", "clicks"]].min(axis=1).clip(lower=0).round().astype(int)
    df["cost"] = df["cost"].clip(lower=0.0)
    df["bid"] = df["bid"].clip(lower=1e-6)
    return df


def score_keywords(df: pd.DataFrame) -> pd.DataFrame:
    scored = (
        df.groupby("keyword_entity", as_index=False)
        .agg(
            n_rows=("keyword_entity", "size"),
            n_unique_bids=("bid", "nunique"),
            n_days=("date", lambda s: s.dt.date.nunique()),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            impressions=("impressions", "sum"),
            cost=("cost", "sum"),
        )
        .sort_values(
            ["n_unique_bids", "n_days", "clicks", "conversions", "impressions", "cost"],
            ascending=[False, False, False, False, False, False],
        )
        .reset_index(drop=True)
    )
    return scored


def rank_rows_within_keyword(keyword_df: pd.DataFrame) -> pd.DataFrame:
    x = keyword_df.copy()
    bid_counts = x.groupby("bid")["bid"].transform("size")
    x["bid_rarity"] = 1.0 / bid_counts
    x = x.sort_values(
        ["bid_rarity", "clicks", "conversions", "impressions", "cost", "date"],
        ascending=[False, False, False, False, False, False],
    )
    return x


def select_informative_subset(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or max_rows >= len(df):
        return df.sort_values(["date", "keyword_entity"]).reset_index(drop=True)

    keyword_scores = score_keywords(df)
    selected_parts: List[pd.DataFrame] = []
    used_rows = 0

    for _, row in keyword_scores.iterrows():
        kw = row["keyword_entity"]
        kw_df = df.loc[df["keyword_entity"] == kw].copy()
        kw_n = len(kw_df)

        if used_rows + kw_n <= max_rows:
            selected_parts.append(kw_df)
            used_rows += kw_n
            continue

        remaining = max_rows - used_rows
        if remaining <= 0:
            break

        ranked = rank_rows_within_keyword(kw_df)
        selected_parts.append(ranked.head(remaining).copy())
        used_rows += remaining
        break

    out = pd.concat(selected_parts, ignore_index=True) if selected_parts else df.iloc[0:0].copy()
    out = out.sort_values(["date", "keyword_entity", "bid"]).reset_index(drop=True)
    return out


def print_subset_report(full_df: pd.DataFrame, subset_df: pd.DataFrame) -> None:
    full_keywords = full_df["keyword_entity"].nunique()
    subset_keywords = subset_df["keyword_entity"].nunique()
    full_var = int(full_df.groupby("keyword_entity")["bid"].nunique().gt(1).sum())
    subset_var = int(subset_df.groupby("keyword_entity")["bid"].nunique().gt(1).sum())

    print("=" * 72)
    print("Informative subset selection report")
    print("=" * 72)
    print(f"Full rows:                 {len(full_df)}")
    print(f"Subset rows:               {len(subset_df)}")
    print(f"Full keywords:             {full_keywords}")
    print(f"Subset keywords:           {subset_keywords}")
    print(f"Full exploratory keywords: {full_var}")
    print(f"Subset exploratory keys:   {subset_var}")
    if len(subset_df) > 0:
        print(f"Subset date range:         {subset_df['date'].min().date()} to {subset_df['date'].max().date()}")
        print(f"Subset clicks:             {int(subset_df['clicks'].sum())}")
        print(f"Subset conversions:        {int(subset_df['conversions'].sum())}")
        print(f"Subset cost:               {subset_df['cost'].sum():.2f}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=500)
    args = parser.parse_args()

    full_df = load_and_normalise(args.input)
    subset_df = select_informative_subset(full_df, max_rows=args.max_rows)
    print_subset_report(full_df, subset_df)

    subset_df.to_csv(args.output, index=False)
    print(f"Saved subset to: {args.output}")


if __name__ == "__main__":
    main()
