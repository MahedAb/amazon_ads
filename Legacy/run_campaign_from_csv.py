import pandas as pd
from bayesian_adcomb_core import KeywordState, BayesianAdComB


def run_campaign_from_csv(
    csv_path: str,
    keyword_name: str = "candy",
    total_budget: float = 1000.0,
    total_days: int | None = None,
    mode: str = "PT",
    q_cv: int = 70,
    q_cost: int = 60,
    n_samples: int = 5_000,
    bid_grid=None,
    bid_col: str = "keywordBid",
    imp_col: str = "impressions",
    click_col: str = "clicks",
    cost_col: str = "cost",
    cv_col: str = "purchases30d",
    alt_cv_col: str = "sales30d",
):
    df = pd.read_csv(csv_path)

    if cv_col in df.columns:
        cv_source = cv_col
    elif alt_cv_col in df.columns:
        cv_source = alt_cv_col
    elif "cv" in df.columns:
        cv_source = "cv"
    else:
        raise ValueError("CSV must contain a conversion column: purchases30d/sales30d/cv")

    if total_days is None:
        total_days = len(df)

    if bid_grid is None:
        bid_grid = sorted(df[bid_col].dropna().unique())
        if len(bid_grid) == 0:
            raise ValueError(f"No bids found in CSV column {bid_col}")

    keyword = KeywordState(keyword_name, bid_grid)
    campaign = BayesianAdComB(
        keywords=[keyword],
        total_budget=total_budget,
        total_days=total_days,
        mode=mode,
        q_cv=q_cv,
        q_cost=q_cost,
        n_samples=n_samples,
    )

    total_cvs = 0
    total_cost = 0.0

    print("=" * 80)
    print(f"Running campaign from CSV: {csv_path}")
    print("=" * 80)

    for day, row in df.iterrows():
        bids = campaign.decide()

        r = {
            "bid": float(row[bid_col]),
            "imp": int(row[imp_col]),
            "click": int(row[click_col]),
            "cv": int(row[cv_source]),
            "cost": float(row[cost_col]),
        }

        campaign.observe({keyword_name: r})

        total_cvs += r["cv"]
        total_cost += r["cost"]

        print(
            f"day {day+1:>2} bid={bids[keyword_name]:.2f} imp={r['imp']} "
            f"click={r['click']} cv={r['cv']} cost={r['cost']:.2f} "
            f"remaining_budget={campaign.remaining_budget:.2f}"
        )

    print("=" * 80)
    print(f"Total conversions : {total_cvs}")
    print(f"Total cost        : {total_cost:.1f}")
    print(f"Budget used       : {campaign.total_budget - campaign.remaining_budget:.1f} / {campaign.total_budget:.1f}")

    return campaign


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run BayesianAdComB on a CSV file")
    parser.add_argument("csv_path", help="Path to the input CSV file")
    parser.add_argument("--keyword", default="candy", help="Keyword name to use")
    parser.add_argument("--budget", type=float, default=1000.0, help="Total campaign budget")
    parser.add_argument("--days", type=int, default=None, help="Total campaign days (default = CSV length)")
    parser.add_argument("--mode", choices=["PT", "TS", "MEAN"], default="PT")
    parser.add_argument("--q_cv", type=int, default=70)
    parser.add_argument("--q_cost", type=int, default=60)
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument("--bid_col", default="keywordBid")
    parser.add_argument("--imp_col", default="impressions")
    parser.add_argument("--click_col", default="clicks")
    parser.add_argument("--cost_col", default="cost")
    parser.add_argument("--cv_col", default="purchases30d")
    parser.add_argument("--alt_cv_col", default="sales30d")

    args = parser.parse_args()

    run_campaign_from_csv(
        csv_path=args.csv_path,
        keyword_name=args.keyword,
        total_budget=args.budget,
        total_days=args.days,
        mode=args.mode,
        q_cv=args.q_cv,
        q_cost=args.q_cost,
        n_samples=args.samples,
        bid_col=args.bid_col,
        imp_col=args.imp_col,
        click_col=args.click_col,
        cost_col=args.cost_col,
        cv_col=args.cv_col,
        alt_cv_col=args.alt_cv_col,
    )
