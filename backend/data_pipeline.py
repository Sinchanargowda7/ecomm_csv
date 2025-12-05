from __future__ import annotations
import pandas as pd
from io import BytesIO  # Lets pandas read from in-memory data (like an upload)
from typing import Union
import os

REQUIRED_COLS = [
    "InvoiceNo", "StockCode", "Description",
    "Quantity", "InvoiceDate", "UnitPrice",
    "CustomerID", "Country"
]


def load_excel(source, sheet_name: str = "retail"):
    """
    Load either Excel (.xlsx) or CSV (.csv) into a pandas DataFrame.
    Automatically detects file type.
    """
    # If uploaded file (bytes)
    if isinstance(source, (bytes, bytearray)):
        try:
            # Try Excel first
            return pd.read_excel(BytesIO(source), sheet_name=sheet_name)
        except Exception:
            # Fall back to CSV
            return pd.read_csv(BytesIO(source))
    else:
        # If it's a file path
        ext = os.path.splitext(str(source))[1].lower()
        if ext in [".xlsx", ".xls"]:
            return pd.read_excel(source, sheet_name=sheet_name)
        elif ext == ".csv":
            return pd.read_csv(source)
        else:
            raise ValueError(f"Unsupported file type: {ext}")


def clean_and_prepare(
    df: pd.DataFrame,
    drop_cancellations: bool = True,
    positive_only: bool = True,
) -> pd.DataFrame:
    """Minimal cleaning for CLV."""

    # Fixes column names that have extra spaces (e.g., "CustomerID ")
    df = df.rename(columns={c: c.strip() for c in df.columns})

    # Checks if all columns from REQUIRED_COLS are present
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # A CLV model is useless without a customer, so drop rows with no ID
    df = df.dropna(subset=["CustomerID"]).copy()

    # remove cancellations (invoices starting with 'C')
    if drop_cancellations:
        df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

    # keep positive quantity & price
    # Keep only rows for "real" purchases (Quantity > 0 and UnitPrice > 0)
    if positive_only:
        df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    # Convert columns to their proper data types
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(str)

    # The most important feature: calculate the total spend for each line item
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    return df
