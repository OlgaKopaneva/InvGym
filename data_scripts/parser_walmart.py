"""
Parser for the M5 / Walmart dataset (Kaggle "m5-forecasting-accuracy").

Input directory must contain:
    sales_train_evaluation.csv, sell_prices.csv, calendar.csv

Output: 4 CSV files in InvGym format (columns: store_id, item_id, then one
column per date formatted as dd.mm.yyyy; rows correspond to store/item pairs):
    sales.csv  - daily demand (taken directly from the dataset)
    prices.csv  - daily sale price (weekly price broadcast to days)
    replenishment_prices.csv  - 0.6 * sale price (no purchase price in the dataset)
    available.csv - initial inventory, set to (mean demand / 3) for every date of 
                    a given store/item pair (no real inventory data in the dataset)

"""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

def _formatted_dates(calendar_df):
    """Return (day_col -> 'dd.mm.yyyy' str, day_col -> wm_yr_wk) in calendar order."""
    day_to_date = {
        d: datetime.strptime(date_str, "%Y-%m-%d").strftime("%d.%m.%Y")
        for d, date_str in zip(calendar_df["d"], calendar_df["date"])
    }
    day_to_week = dict(zip(calendar_df["d"], calendar_df["wm_yr_wk"]))
    return day_to_date, day_to_week


def load_sales(input_dir):
    """Load demand data, keep only store_id/item_id + day columns."""
    path = Path(input_dir) / "sales_train_evaluation.csv"
    sales = pd.read_csv(path)

    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales = sales[["store_id", "item_id"] + day_cols].copy()
    for col in day_cols:
        sales[col] = pd.to_numeric(sales[col], downcast="integer")

    return sales, day_cols


def load_daily_prices(input_dir, day_cols, day_to_week):
    """
    Build a (store_id, item_id) x day_cols price matrix from the weekly
    sell_prices table, without ever materializing a day-level merge.
    """
    path = Path(input_dir) / "sell_prices.csv"
    sell_prices = pd.read_csv(
        path,
        dtype={
            "store_id": "category",
            "item_id": "category",
            "wm_yr_wk": "int32",
            "sell_price": "float32",
        },
    )

    weekly = sell_prices.pivot_table(
        index=["store_id", "item_id"],
        columns="wm_yr_wk",
        values="sell_price",
        aggfunc="mean",
    )

    week_sequence = [day_to_week[d] for d in day_cols]
    # broadcast week -> day by selecting (possibly repeated) week columns
    daily = weekly.reindex(columns=week_sequence)
    daily.columns = day_cols

    # a pair may miss a price for a handful of weeks (e.g. promo gaps);
    # carry the nearest known price forward/backward along the timeline
    daily = daily.ffill(axis=1).bfill(axis=1)

    return daily.reset_index()


def build_available(sales, day_cols):
    """Initial inventory = mean demand of the pair / 3, constant across dates."""
    available = sales[["store_id", "item_id"]].copy()
    mean_demand = sales[day_cols].mean(axis=1) / 3
    values = mean_demand.round().astype(int)
    for col in day_cols:
        available[col] = values
    return available


def build_replenishment_prices(prices, day_cols):
    rep = prices[["store_id", "item_id"]].copy()
    rep[day_cols] = (prices[day_cols] * 0.6).round(2)
    return rep


def restrict_to_common_pairs(frames, day_cols):
    """Keep only (store_id, item_id) pairs present (with data) in all frames."""
    pair_sets = []
    for df in frames:
        pairs = set(zip(df["store_id"], df["item_id"]))
        pair_sets.append(pairs)
    common = set.intersection(*pair_sets)

    result = []
    for df in frames:
        mask = list(zip(df["store_id"], df["item_id"]))
        mask = pd.Series(mask, index=df.index).isin(common)
        filtered = df[mask].sort_values(["store_id", "item_id"]).reset_index(drop=True)
        result.append(filtered)
    return result


def parse(input_dir):
    calendar = pd.read_csv(Path(input_dir) / "calendar.csv")
    day_to_date, day_to_week = _formatted_dates(calendar)

    sales, day_cols = load_sales(input_dir)
    prices = load_daily_prices(input_dir, day_cols, day_to_week)

    # drop pairs for which no price was ever found (ffill/bfill left NaNs)
    prices = prices.dropna(subset=day_cols)

    available = build_available(sales, day_cols)
    replenishment_prices = build_replenishment_prices(prices, day_cols)

    sales, prices, replenishment_prices, available = restrict_to_common_pairs(
        [sales, prices, replenishment_prices, available], day_cols
    )

    date_cols = [day_to_date[d] for d in day_cols]
    for df in (sales, prices, replenishment_prices, available):
        df.columns = ["store_id", "item_id"] + date_cols

    return sales, prices, replenishment_prices, available


def save_results(sales, prices, replenishment_prices, available, output_dir):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for name, df in (
        ("sales", sales),
        ("prices", prices),
        ("replenishment_prices", replenishment_prices),
        ("available", available),
    ):
        df.to_csv(Path(output_dir) / f"{name}.csv", index=False)
        print(f"Saved: {name}.csv ({len(df)} rows)")


def main():
    if len(sys.argv) < 2:
        print(
            "To use: python3 -m data_scripts.parser_walmart <input_dir> [output_dir]\n"
            "  <input_dir> must contain sales_train_evaluation.csv, sell_prices.csv, calendar.csv"
        )
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "data_public/wm"

    print("Parsing M5/Walmart dataset...")
    sales, prices, replenishment_prices, available = parse(input_dir)
    print(f"Parsed {len(sales)} store/item pairs, {len(sales.columns) - 2} dates")

    print("Saving...")
    save_results(sales, prices, replenishment_prices, available, output_dir)


if __name__ == "__main__":
    main()
