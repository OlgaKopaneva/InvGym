import json
from pathlib import Path

import numpy as np
import pandas as pd


def to_3d(init_inv, prices, replenishment_prices, sales):
    def _fill_prices(df, col):
        # 0 -> NaN -> forward fill -> backward fill (where forward failed) -> 0 (for the rest)
        df[col] = df[col].replace(0, np.nan).ffill(axis=1).bfill(axis=1).fillna(0)

    def _make_sorting_map(col):
        sorted_ids = sorted(col.unique())
        return {id: i for i, id in enumerate(sorted_ids)}

    def _fill_block(src_df, out, dtype=np.float32):
        # srs_df shape: (n_pairs, n_dates)
        # out shape: (n_dates, S, I)
        s = src_df["store_id"].map(store_id2ix).to_numpy()
        i = src_df["item_id"].map(item_id2ix).to_numpy()
        # (n_pairs, n_dates)
        d = src_df.loc[:, date_cols].to_numpy(dtype=dtype)
        # vectorized scatter assignment
        out[:, s, i] = d.T
        # ... or in case of duplicates in (store_id, item_id) per df you want accumulate
        # np.add.at(out, (s, i, slice(None)), d)

    store_id2ix = _make_sorting_map(sales["store_id"])
    item_id2ix = _make_sorting_map(sales["item_id"])

    date_cols = sales.columns[2:]
    _fill_prices(prices, date_cols)
    _fill_prices(replenishment_prices, date_cols)

    n_stores, n_items, n_dates = len(store_id2ix), len(item_id2ix), len(date_cols)

    sales_3d = np.zeros((n_dates, n_stores, n_items), dtype=np.int32)
    prices_3d = np.zeros_like(sales_3d, dtype=np.float32)
    replenishment_prices_3d = np.zeros_like(prices_3d)
    init_inv_3d = np.zeros_like(sales_3d)

    _fill_block(sales, sales_3d, dtype=np.int32)
    _fill_block(prices, prices_3d)
    _fill_block(replenishment_prices, replenishment_prices_3d)
    _fill_block(init_inv, init_inv_3d, dtype=np.int32)

    fill_replenishment_prices(replenishment_prices_3d)
    fill_sale_prices(prices_3d)

    return date_cols, init_inv_3d, prices_3d, replenishment_prices_3d, sales_3d


def validate_data_alignment(prices, replenishment_prices, sales, key):
    def uq_ids(ds):
        return set(ds[key].unique())

    # check ids in all of them are the same
    assert uq_ids(sales) == uq_ids(prices) == uq_ids(replenishment_prices)


def fill_replenishment_prices(rp):
    # having zero costs of good may lead to unconstrained ordering of such goods!
    # Propagate item costs to other stores then set arbitrary for the reset
    max_costs = rp.max(axis=(0, 1), keepdims=True)
    assert max_costs.shape == (1, 1, rp.shape[2])

    max_costs = np.broadcast_to(max_costs, rp.shape)
    rp[rp == 0] = max_costs[rp == 0]
    rp[rp == 0] = 100.0
    

def fill_sale_prices(sp):
    # Equivalent to fill_replenishment_prices for sale_prices
    max_prices = sp.max(axis=(0, 1), keepdims=True)  
    assert max_prices.shape == (1, 1, sp.shape[2])
    
    max_prices = np.broadcast_to(max_prices, sp.shape)
    sp[sp == 0] = max_prices[sp == 0]
    sp[sp == 0] = 100.0


def maybe_filter_dataset(
        use_filtering, filter_path, init_inv, prices, replenishment_prices, sales,
        print_correction=True
):
    if not use_filtering:
        return init_inv, prices, replenishment_prices, sales

    def _assert_is_sorted(arr, filter_path, name):
        arr = list(arr)
        sorted_arr = sorted(set(arr))
        if arr != sorted_arr:
            print(f'Filter on "{name}" is not sorted!')
            if print_correction:
                print(f'Replace your filter (in {filter_path}) with:')
                print_str = '"' + '",\n"'.join(sorted_arr) + '"'
                print(print_str)
                print()

    with open(filter_path) as f:
        filters = json.load(f)
        item_ids_for_filtering = filters.get("item_ids_for_filtering", [])
        store_ids_for_filtering = filters.get("store_ids_for_filtering", [])
    
    _assert_is_sorted(item_ids_for_filtering, filter_path, "item_ids_for_filtering")
    _assert_is_sorted(store_ids_for_filtering, filter_path, "store_ids_for_filtering")

    if item_ids_for_filtering:
        sales = sales[sales["item_id"].isin(item_ids_for_filtering)]
        prices = prices[prices["item_id"].isin(item_ids_for_filtering)]
        replenishment_prices = replenishment_prices[
            replenishment_prices["item_id"].isin(item_ids_for_filtering)
        ]
        init_inv = init_inv[init_inv["item_id"].isin(item_ids_for_filtering)]

    if store_ids_for_filtering:
        sales = sales[sales["store_id"].isin(store_ids_for_filtering)]
        prices = prices[prices["store_id"].isin(store_ids_for_filtering)]
        replenishment_prices = replenishment_prices[
            replenishment_prices["store_id"].isin(store_ids_for_filtering)
        ]
        init_inv = init_inv[init_inv["store_id"].isin(store_ids_for_filtering)]
    return init_inv, prices, replenishment_prices, sales


def load_dataset(data_path: Path):
    def _read_with_cache(fp: Path):
        fp_pq = (fp.parent / 'compressed' / fp.name).with_suffix('.parquet')
        if fp_pq.exists():
            return pd.read_parquet(fp_pq)
        df = pd.read_csv(fp)

        fp_pq.parent.mkdir(exist_ok=True)
        df.to_parquet(fp_pq, compression="zstd", compression_level=3)
        return df

    sales = _read_with_cache(data_path / "sales.csv")
    prices = _read_with_cache(data_path / "prices.csv")
    replenishment_prices = _read_with_cache(data_path / "replenishment_prices.csv")
    init_inv = _read_with_cache(data_path / "available.csv")

    # Fix to be able to use predictions as train data
    sales[["store_id", "item_id"]] = sales[["store_id", "item_id"]].astype(str)
    prices[["store_id", "item_id"]] = prices[["store_id", "item_id"]].astype(str)
    replenishment_prices[["store_id", "item_id"]] = replenishment_prices[
        ["store_id", "item_id"]
    ].astype(str)
    init_inv[["store_id", "item_id"]] = init_inv[["store_id", "item_id"]].astype(str)

    return init_inv, prices, replenishment_prices, sales


def aggregate_to_weekly_df(init_inv, prices, replenishment_prices, sales):
    date_cols = sales.columns[2:]
    dates = pd.to_datetime(list(date_cols), format="%d.%m.%Y")
    
    date_to_week = pd.DataFrame({
        'date': dates,
        'date_str': date_cols
    })
    date_to_week['week'] = date_to_week['date'].dt.isocalendar().week
    date_to_week['year'] = date_to_week['date'].dt.year

    date_to_week['week_id'] = (
        date_to_week['year'].astype(str) + '_' + 
        date_to_week['week'].astype(str)
    )
    
    week_groups = date_to_week.groupby('week_id', sort=False)
    week_first_dates = week_groups['date_str'].first().tolist()
    
    # mapping: old dates -> first day of week
    date_to_week_first = date_to_week.merge(
        week_groups['date_str'].first().reset_index(),
        on='week_id',
        suffixes=('', '_week')
    )
    date_mapping = dict(zip(
        date_to_week_first['date_str'], 
        date_to_week_first['date_str_week']
    ))
    
    def _aggregate_df(df, agg_func):
        aggregated_data = {}
        
        for week_date in week_first_dates:
            week_day_cols = [
                col for col in date_cols 
                if date_mapping.get(col) == week_date
            ]
            
            if week_day_cols:
                aggregated_data[week_date] = df[week_day_cols].apply(agg_func, axis=1)
                
        result = pd.concat([
            df[['store_id', 'item_id']].copy(),
            pd.DataFrame(aggregated_data)
        ], axis=1)
        
        return result
    
    # aggregate for sales, prices, rep_prices
    weekly_sales = _aggregate_df(sales, 'sum') 
    weekly_prices = _aggregate_df(prices, 'mean')
    weekly_replenishment_prices = _aggregate_df(replenishment_prices, 'mean')
    
    # for init_inv - real data of first day of every week
    init_inv_data = {}
    for week_date in week_first_dates:        
        if week_date in init_inv.columns:
            init_inv_data[week_date] = init_inv[week_date]
        else:
            init_inv_data[week_date] = 0
            
    weekly_init_inv = pd.concat([
        init_inv[['store_id', 'item_id']].copy(),
        pd.DataFrame(init_inv_data)
    ], axis=1)
    
    return weekly_init_inv, weekly_prices, weekly_replenishment_prices, weekly_sales


def aggregate_stores_to_single(init_inv, prices, replenishment_prices, sales):
    date_cols = sales.columns[2:]

    def _agg(df, agg_func):
        result = df.groupby('item_id')[date_cols].agg(agg_func).reset_index()
        result.insert(0, 'store_id', 'all')
        return result

    return (
        _agg(init_inv, 'mean'),
        _agg(prices, 'mean'),
        _agg(replenishment_prices, 'mean'),
        _agg(sales, 'sum'),
    )
    

def save_item_id_mapping(sales, out_path):
    # same to _make_sorting_map in to_3D()
    sorted_ids = sorted(sales['item_id'].unique())
    mapping = {item_id: idx for idx, item_id in enumerate(sorted_ids)}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(mapping, f, indent=2)
        
    print("item_id -> index mapping:")
    for item_id, idx in sorted(mapping.items(), key=lambda x: x[1]):
        print(f"  [{idx:3d}] {item_id}")
    return mapping
