# generate_dataset.py
"""
Realistic E-commerce CLV Dataset Generator with explicit non-buyer types.

This version fixes timedelta -> days conversion by dividing by np.timedelta64(1,'D'),
which avoids pandas astype issues across versions.

Outputs: data/customer_model.csv
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# ------------------ CONFIG ------------------
TOTAL_CUSTOMERS = 1_000_000     # change to 100_000, 500_000, 2_000_000 as desired
OUTPUT_FILE = "customer_model.csv"
OUT_DIR = "data"

# proportions (must sum to 1.0)
# P_ABS_NONBUYER = 0.10   # never purchased
# P_DORMANT = 0.10        # purchased historically but inactive now
# P_BUYER = 0.80          # will purchase in horizon

# --- NEW RANDOMIZED VERSION ---
# Generate one set of random proportions for the whole script run.
# We use alpha=(10, 10, 80) which are based on your original 10%/10%/80% split.
# This means the random values will be *centered around* those original values.
# A higher sum (e.g., 100, 100, 800) would make them *less* random.
props = np.random.dirichlet(alpha=(10, 10, 80))
P_ABS_NONBUYER = props[0]
P_DORMANT = props[1]
P_BUYER = props[2]
# --- END NEW ---

RANDOM_SEED = 42
CHUNK_SIZE = 200_000    # chunk size to generate at a time
np.random.seed(RANDOM_SEED)


# ------------------ helper functions ------------------
def random_date(start, end, n):
    """Generate n random datetimes between start and end (numpy array)."""
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp())
    r = np.random.randint(start_ts, end_ts + 1, size=n)
    return pd.to_datetime(r, unit="s")


def make_registration_dates(n):
    """Registration / first purchase dates sampled over a range."""
    return random_date(datetime(2018, 1, 1), datetime(2024, 6, 1), n)


# ------------------ single-chunk generation ------------------
def generate_chunk(start_cid, count):
    """
    Generate 'count' customers with contiguous IDs starting at start_cid.
    Returns a DataFrame of size 'count'.
    """
    today = pd.to_datetime(datetime(2025, 1, 1))

    cids = np.arange(start_cid, start_cid + count)

    # assign customer types
    choices = np.random.choice(
        ["abs_nonbuyer", "dormant", "buyer"],
        size=count,
        p=[P_ABS_NONBUYER, P_DORMANT, P_BUYER]
    )

    # FirstPurchaseDate
    first_purchase = make_registration_dates(count)

    # generate last_purchase as first_purchase + history_days
    history_days = np.random.randint(30, 1200, size=count)
    last_purchase = first_purchase + pd.to_timedelta(history_days, unit="D")
    # cap last_purchase to today (vectorized)
    last_purchase = pd.to_datetime(np.minimum(last_purchase.values.astype('datetime64[ns]'), np.datetime64(today)))

    # RecencyDays: days between today and last_purchase (safe vectorized computation)
    # (today - last_purchase) -> timedelta64[ns] array; divide by np.timedelta64(1,'D') -> days as float
    recency_days = np.maximum(1, ((pd.to_datetime(today) - pd.to_datetime(last_purchase)).values / np.timedelta64(1, 'D')).astype(int))

    # CustomerAgeDays
    customer_age_days = np.maximum(1, ((pd.to_datetime(today) - pd.to_datetime(first_purchase)).values / np.timedelta64(1, 'D')).astype(int))

    # Base behavior: total orders distribution for people who have purchased historically
    total_orders = np.random.poisson(lam=4, size=count) + 1
    total_orders = np.clip(total_orders, 0, 50)

    # AvgOrderValue: use lognormal then rescale to get realistic spread
    avg_order_value = np.random.lognormal(mean=7.5, sigma=0.6, size=count)
    avg_order_value = np.clip(avg_order_value, 100, 60_000)
    lo, hi = np.percentile(avg_order_value, [5, 95])
    avg_order_value = 500 + (avg_order_value - lo) / (hi - lo + 1e-9) * (10000 - 500)
    avg_order_value = np.clip(avg_order_value, 50, 100000)

    total_spend = np.round(total_orders * avg_order_value, 2)
    spend_per_day = np.round(total_spend / np.maximum(1, customer_age_days), 4)

    # masks for types
    abs_mask = (choices == "abs_nonbuyer")
    dormant_mask = (choices == "dormant")
    buyer_mask = (choices == "buyer")

    # enforce absolute non-buyers: zero historical spend/orders
    total_orders[abs_mask] = 0
    avg_order_value[abs_mask] = 0.0
    total_spend[abs_mask] = 0.0
    spend_per_day[abs_mask] = 0.0

    # dormant: increase recency and reduce recent spend
    idx_dorm = np.where(dormant_mask)[0]
    if len(idx_dorm) > 0:
        extra = np.random.randint(365, 1300, size=len(idx_dorm))
        recency_days[idx_dorm] = np.minimum(recency_days[idx_dorm] + extra, 3000)
        spend_per_day[idx_dorm] = spend_per_day[idx_dorm] * np.random.uniform(0.2, 0.6, size=len(idx_dorm))

    # buyers: add some premium users
    idx_buy = np.where(buyer_mask)[0]
    if len(idx_buy) > 0:
        premium_idx = np.random.choice(idx_buy, size=max(1, int(0.10 * len(idx_buy))), replace=False)
        avg_order_value[premium_idx] = avg_order_value[premium_idx] * np.random.uniform(1.5, 4.0, size=len(premium_idx))
        total_spend[premium_idx] = np.round(total_orders[premium_idx] * avg_order_value[premium_idx], 2)
        spend_per_day[premium_idx] = np.round(total_spend[premium_idx] / np.maximum(1, customer_age_days[premium_idx]), 4)

    df = pd.DataFrame({
        "CustomerID": cids,
        "FirstPurchaseDate": first_purchase,
        "LastPurchaseDate": last_purchase,
        "RecencyDays": recency_days,
        "TotalOrders": total_orders,
        "AvgOrderValue": np.round(avg_order_value, 2),
        "TotalSpend": np.round(total_spend, 2),
        "SpendPerDay": spend_per_day,
        "CustomerAgeDays": customer_age_days,
    }, columns=[
        "CustomerID", "FirstPurchaseDate", "LastPurchaseDate", "RecencyDays",
        "TotalOrders", "AvgOrderValue", "TotalSpend", "SpendPerDay", "CustomerAgeDays"
    ])

    # ------------------ Create FutureSpend target ------------------
    n = count
    rec = df["RecencyDays"].values.astype(float)
    tot = df["TotalSpend"].values.astype(float)
    aov = df["AvgOrderValue"].values.astype(float)
    freq = df["TotalOrders"].values.astype(float)
    spd = df["SpendPerDay"].values.astype(float)

    # Weighted formula (scale freq/spd terms so they matter)
    base_future = (0.30 * tot) + (0.25 * aov) + (0.20 * freq * 100) + (0.15 * spd * 30) + (0.10 * np.maximum(0, 1000 - rec))
    noise = np.random.uniform(0.9, 1.1, size=n)
    future_spend = base_future * noise

    # set future_spend = 0 for non-buyers and dormant
    future_spend[abs_mask] = 0.0
    future_spend[dormant_mask] = 0.0

    future_spend = np.round(np.clip(future_spend, 0.0, 200_000.0), 2)
    df["FutureSpend"] = future_spend

    # ensure historical consistency
    df.loc[df["TotalOrders"] == 0, ["AvgOrderValue", "TotalSpend", "SpendPerDay"]] = 0.0

    return df


# ------------------ orchestration ------------------
def generate_dataset(total_customers=TOTAL_CUSTOMERS, chunk_size=CHUNK_SIZE):
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR, exist_ok=True)

    frames = []
    start_cid = 10000
    remaining = total_customers
    print(f"Starting generation: total_customers={total_customers}, chunk_size={chunk_size}")

    while remaining > 0:
        size = min(chunk_size, remaining)
        print(f"Generating chunk: CustomerID {start_cid} -> {start_cid + size - 1} (count={size})")
        df_chunk = generate_chunk(start_cid, size)
        frames.append(df_chunk)
        start_cid += size
        remaining -= size

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, OUTPUT_FILE)
    df_all.to_csv(out_path, index=False)
    print(f"\n✔ Dataset saved: {out_path}")
    print(f"✔ Total rows: {len(df_all):,}")
    print(f"✔ Absolute non-buyers (TotalOrders==0): {(df_all.TotalOrders==0).sum():,} ({(df_all.TotalOrders==0).mean():.2%})")
    dormant_count = df_all[(df_all.FutureSpend == 0) & (df_all.TotalOrders > 0)].shape[0]
    print(f"✔ Dormant users (historical orders, future=0): {dormant_count:,}")
    print(f"✔ Buyers (FutureSpend>0): {(df_all.FutureSpend>0).sum():,}")

    return out_path


if __name__ == "__main__":
    generate_dataset()
