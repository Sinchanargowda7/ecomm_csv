from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import timedelta
from typing import Tuple, Dict, Any, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from xgboost import XGBRegressor

# --- Function 1: For PRE-AGGREGATED Data ---
def prepare_from_aggregated(
    df: pd.DataFrame,
    target_col: str = "FutureSpend",
    id_col: str = "CustomerID",
    drop_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    # """
    # This function is used when your data is *already* one-row-per-customer
    # (like your 'customer_model.csv').
    # Its job is to separate the features (X) from the target (y).
    # """
    """
    Prepare X, y, ds (dataset) from an aggregated per-customer dataframe.

    - df: input DataFrame (one row per customer)
    - target_col: name of the column to predict (FutureSpend)
    - id_col: customer id column name
    - drop_cols: additional columns to drop from features (list)
    Returns: (X, y, ds) where:
      - X is a DataFrame (index = CustomerID) with numeric feature columns
      - y is a numpy array of target values (aligned with X.index)
      - ds is the full per-customer DataFrame (index = CustomerID) including the target
    """
    if id_col not in df.columns:
        raise ValueError(f"{id_col} not found in dataframe")

    if target_col not in df.columns:
        raise ValueError(f"{target_col} not found in dataframe")

    # working copy
    ds = df.copy()

    # ensure index is string CustomerID so selects later match
    ds[id_col] = ds[id_col].astype(str)
    ds = ds.set_index(id_col)   # Set CustomerID as the index

    # optional: parse datetime-like strings for FirstPurchase/LastPurchase if present
    for dt_col in ("FirstPurchase", "LastPurchase"):
        if dt_col in ds.columns:
            try:
                ds[dt_col] = pd.to_datetime(ds[dt_col])
            except Exception:
                # leave as-is if parsing fails
                pass

    # remove target from features
    drop_list = [target_col]
    if drop_cols:
        drop_list.extend(drop_cols)

    # Select numeric columns for features (automatic)
    numeric_cols = ds.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude any drop_list from numeric features
    X_cols = [c for c in numeric_cols if c not in drop_list]

    # If there are no numeric columns (unlikely), fall back to all but target
    if not X_cols:
        X = ds.drop(columns=[target_col]).copy()
    else:
        X = ds[X_cols].copy()

    # Fill missing values simply (0.0). If you want advanced imputation, extend here.
    X = X.fillna(0.0)

    # create y vector (fill missing with 0.0)
    y = ds[target_col].fillna(0.0).values

    return X, y, ds


# --- Function 2: For RAW Transactional Data ---
# This section builds a feature-set from raw transactions
# using RFM (Recency, Frequency, Monetary) analysis.

def _rfm_at_cutoff(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """
    Compute RFM-style features up to a cutoff date.

    Definitions:
      - Recency  = days since the last purchase (up to cutoff)
      - Frequency = number of orders (unique InvoiceNo) up to cutoff
      - Monetary  = total spend so far up to cutoff ✅ (sum of Quantity * UnitPrice)
      - DistinctProducts = number of unique StockCodes up to cutoff
      - Orders = same as Frequency (kept for AvgBasket)
      - AvgBasket = Monetary / Orders
    """
    past = df[df["InvoiceDate"] <= cutoff].copy()

    rfm = past.groupby("CustomerID").agg(
        LastDate=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"), # Count of unique orders
        Monetary=("TotalAmount", "sum"),     # ← Monetary = total spend so far (up to cutoff)
        DistinctProducts=("StockCode", "nunique"),
        Orders=("InvoiceNo", "nunique"),
    )

    # Recency (days)
    rfm["Recency"] = (cutoff + timedelta(days=1) - rfm["LastDate"]).dt.days
    # Average basket value- Calculate AvgBasket: How much do they spend per order?
    rfm["AvgBasket"] = rfm["Monetary"] / rfm["Orders"].clip(lower=1)
    # Drop helper column
    rfm = rfm.drop(columns=["LastDate"])
    return rfm



    # This is the main function for building a training set from raw transactions.
    # It splits data into "past" (features) and "future" (target).
    
def build_supervised_dataset(
    df: pd.DataFrame,
    horizon_days: int = 90
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.Timestamp]:
    """
    Build X, y for CLV.

    - cutoff = last_date - horizon_days
    - X = features up to cutoff (includes Monetary = total spend so far)
    - y = FutureSpend = total spend after cutoff within the horizon window
    """
    last_date = df["InvoiceDate"].max()
    cutoff = last_date - timedelta(days=horizon_days)
    
    # 'past' data is used to build features (X)
    past = df[df["InvoiceDate"] <= cutoff].copy()
    # 'future' data is used to build the target (y)
    future = df[df["InvoiceDate"] > cutoff].copy()
    if past.empty or future.empty:
        raise ValueError("Insufficient history vs. horizon. Reduce horizon_days.")

    # Features up to cutoff (Build features (X) using the RFM helper on 'past' data)
    rfm = _rfm_at_cutoff(df, cutoff)

    
    # 2. Add more features like 'TenureDays' (how long they've been a customer)
    first_purchase = past.groupby("CustomerID")["InvoiceDate"].min().rename("FirstPurchase")
    tenure_days = (cutoff - first_purchase).dt.days.clip(lower=0)
    rfm = rfm.join(tenure_days.rename("TenureDays"), how="left").fillna({"TenureDays": 0})

    # Country (mode per customer)
    cust_country = (
        past.sort_values("InvoiceDate")
            .groupby("CustomerID")["Country"]
            .agg(lambda x: x.mode().iat[0] if not x.mode().empty else x.iloc[-1])
    )
    rfm = rfm.join(cust_country.rename("Country"), how="left")

    # Target: future spend after cutoff
    y = future.groupby("CustomerID")["TotalAmount"].sum().rename("FutureSpend")

    # Merge; customers with no future orders → 0
    ds = rfm.join(y, how="left").fillna({"FutureSpend": 0.0})

    # One-hot Country (top 5; rest = Other)
    top_countries = ds["Country"].value_counts().nlargest(5).index
    ds["Country"] = ds["Country"].where(ds["Country"].isin(top_countries), other="Other")
    X = ds.drop(columns=["FutureSpend"])
    X = pd.get_dummies(X, columns=["Country"], drop_first=True)

    y_vec = ds["FutureSpend"].values
    return X, y_vec, ds, cutoff


# summary
def print_training_summary(ds, y, model, features):
    """
    Prints a clean training summary to terminal:
    - dataset stats
    - target breakdown
    - top 5 feature importances
    """

    print("\n\n--- Customer CLV Training Summary ---")

    # Total customers
    total = len(ds)
    print(f"Total customers in dataset: {total:,}\n")

    # Breakdown (FutureSpend > 0 vs 0)
    positive = (y > 0).sum()
    zero = (y == 0).sum()

    print("Breakdown:")
    print(f"💰 FutureSpend > 0 : {positive:,} customers")
    print(f"❌ FutureSpend = 0 : {zero:,} customers\n")

    # Feature importance - only first 5
    if hasattr(model, "feature_importances_"):
        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        top5 = importance_df.head(5)

        print("--- Top 5 Feature Importance (What the model learned) ---")
        print(top5.to_string(index=False))
    else:
        print("Model does not support feature_importances_.")


def train_clv_model(
    X: pd.DataFrame,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    max_depth: int = 6,
):
    """
    Train an XGBoost regressor on CLV features.
    Prints R² and MAE in terminal. Returns dict: model, r2, mae, features.
    """
    

    # split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # XGBoost model
    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        verbosity=0
    )

    model.fit(Xtr, ytr)

    # evaluate
    pred = model.predict(Xte)
    r2 = float(r2_score(yte, pred))
    mae = float(mean_absolute_error(yte, pred))

    # terminal output
    print("\nModel Training Completed (XGBoost)")
    print(f"R² Score: {r2:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}\n")

    return {
        "model": model,
        "r2": r2,
        "mae": mae,
        "features": list(X.columns)
    }



def save_artifacts(model, features: List[str], path: str) -> None:
    """Save model + feature names (ensures correct column alignment at predict time)."""
    joblib.dump({"model": model, "features": features}, path)

def load_artifacts(path: str):
    """Load model + feature names."""
    obj = joblib.load(path)
    return obj["model"], obj["features"]
