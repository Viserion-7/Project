"""In-memory CSV loading, validation, cleaning, and P&L reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

NUMERIC_COLUMNS: list[str] = [
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "madras": "Chennai",
    "chennai": "Chennai",
    "new delhi": "Delhi",
    "delhi": "Delhi",
}


@dataclass
class LoadResult:
    """Result of validating and cleaning an uploaded orders CSV."""

    df: pd.DataFrame | None
    error: str | None = None
    quality_report: dict[str, Any] = field(default_factory=dict)


def _decode_and_read_csv(file_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes in memory and parse into a raw DataFrame."""
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            buffer = io.BytesIO(file_bytes)
            return pd.read_csv(buffer, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise ValueError(f"Unable to decode CSV file as UTF-8 or Latin-1: {last_exc}")


def load_and_clean_orders(file_bytes: bytes, filename: str = "uploaded.csv") -> LoadResult:
    """Validate, clean, and reconcile an uploaded e-commerce CSV strictly in memory."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        return LoadResult(df=None, error=f"The uploaded file '{filename}' is empty.")

    try:
        raw_df = _decode_and_read_csv(file_bytes)
    except pd.errors.EmptyDataError:
        return LoadResult(df=None, error=f"The uploaded file '{filename}' contains no CSV data.")
    except (pd.errors.ParserError, ValueError) as exc:
        return LoadResult(
            df=None,
            error=f"Could not parse '{filename}' as a valid CSV file. Details: {exc}",
        )
    except Exception as exc:
        return LoadResult(
            df=None,
            error=f"Unexpected error reading '{filename}': {exc}",
        )

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    raw_rows = len(raw_df)
    if raw_rows == 0:
        return LoadResult(df=None, error=f"'{filename}' has headers but 0 data rows.")

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        return LoadResult(
            df=None,
            error=(
                "The uploaded CSV is missing required column(s): "
                + ", ".join(missing_cols)
                + "."
            ),
        )

    df = raw_df[REQUIRED_COLUMNS].copy()

    # Strip leading/trailing whitespace across all string columns
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    # Deduplicate exact rows and duplicate Order_IDs
    exact_dups = int(df.duplicated().sum())
    if exact_dups > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    order_id_dups = int(df.duplicated(subset=["Order_ID"]).sum())
    if order_id_dups > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").reset_index(drop=True)

    # Normalize City names (e.g., Bangalore -> Bengaluru) while preserving valid others
    original_cities = df["City"].copy()
    lower_cities = original_cities.str.lower()
    mapped_cities = lower_cities.map(CITY_ALIASES)
    df["City"] = np.where(mapped_cities.notna(), mapped_cities, original_cities)
    df.loc[df["City"] == "", "City"] = "Unknown"
    city_standardized_count = int((original_cities != df["City"]).sum())

    for cat_col in ("Category", "Product", "Sales_Channel", "Campaign"):
        df.loc[df[cat_col] == "", cat_col] = "Unknown"

    # Parse Order_Date
    parsed_dates = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    df["Order_Date"] = parsed_dates
    df = df[df["Order_Date"].notna()].copy()

    if df.empty:
        return LoadResult(
            df=None,
            error="No rows have a valid 'Order_Date'. Expected date values such as YYYY-MM-DD.",
        )

    # Parse Returned flag cleanly
    ret_norm = df["Returned"].str.lower()
    ret_map = {"yes": True, "true": True, "1": True, "y": True, "no": False, "false": False, "0": False, "n": False}
    mapped_ret = ret_norm.map(ret_map)
    invalid_returned_count = int(mapped_ret.isna().sum())
    df = df[mapped_ret.notna()].copy()
    df["is_returned"] = mapped_ret.loc[df.index].astype(bool)
    df["Returned"] = np.where(df["is_returned"], "Yes", "No")

    if df.empty:
        return LoadResult(
            df=None,
            error="No rows have a valid 'Returned' value (expected Yes/No).",
        )

    # Parse numeric columns
    numeric_coerce_issues: dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        raw_non_empty = df[col] != ""
        converted = pd.to_numeric(df[col], errors="coerce")
        bad_count = int((raw_non_empty & converted.isna()).sum())
        if bad_count > 0:
            numeric_coerce_issues[col] = bad_count
        df[col] = converted

    # Customer_Rating may legitimately be blank; clamp invalid ratings outside [1, 5]
    missing_ratings_count = int(df["Customer_Rating"].isna().sum())
    invalid_rating_range = int(((df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0)).sum())
    df.loc[(df["Customer_Rating"] < 1.0) | (df["Customer_Rating"] > 5.0), "Customer_Rating"] = np.nan

    # Drop rows missing critical financial/operational numerics
    critical_numeric = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Promised_Delivery_Hours",
        "Actual_Delivery_Hours",
        "Contribution_Profit_INR",
    ]
    before_num_drop = len(df)
    df = df.dropna(subset=critical_numeric).copy()
    # Filter impossible negative values for strictly positive/non-negative metrics
    valid_mask = (
        (df["Units"] > 0)
        & (df["List_Price_INR"] >= 0)
        & (df["Discount_Pct"] >= 0)
        & (df["Discount_Pct"] <= 100)
        & (df["Net_Sales_INR"] >= 0)
        & (df["Unit_Cost_INR"] >= 0)
        & (df["Delivery_Cost_INR"] >= 0)
        & (df["Return_Handling_Cost_INR"] >= 0)
        & (df["Promised_Delivery_Hours"] > 0)
        & (df["Actual_Delivery_Hours"] >= 0)
    )
    invalid_numeric_rows = (before_num_drop - len(df)) + int((~valid_mask).sum())
    df = df[valid_mask].copy()

    if df.empty:
        return LoadResult(
            df=None,
            error="All rows failed numeric validation (e.g., negative prices/units or non-numeric financial fields).",
        )

    # Clean Return_Reason consistency
    df.loc[~df["is_returned"], "Return_Reason"] = "Not Returned"
    df.loc[df["is_returned"] & (df["Return_Reason"] == ""), "Return_Reason"] = "Unspecified"

    # Derived financial columns for strict P&L reconciliation
    df["total_cogs_inr"] = df["Units"] * df["Unit_Cost_INR"]
    df["discount_amount_inr"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["realized_revenue_inr"] = np.where(df["is_returned"], 0.0, df["Net_Sales_INR"])
    df["refunded_sales_inr"] = np.where(df["is_returned"], df["Net_Sales_INR"], 0.0)
    df["reconciled_profit_inr"] = (
        df["realized_revenue_inr"]
        - df["total_cogs_inr"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )

    profit_diff = (df["Contribution_Profit_INR"] - df["reconciled_profit_inr"]).abs()
    max_profit_diff = float(profit_diff.max())
    total_profit_diff = float(
        abs(df["Contribution_Profit_INR"].sum() - df["reconciled_profit_inr"].sum())
    )
    profit_mismatch_rows = int((profit_diff > 0.05).sum())

    # Operational derived flags
    df["delivery_delay_hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["is_late"] = df["delivery_delay_hours"] > 0
    df["is_loss_order"] = df["reconciled_profit_inr"] < 0
    df["Order_Date_Only"] = df["Order_Date"].dt.date

    df["discount_band"] = pd.cut(
        df["Discount_Pct"],
        bins=[-0.001, 10.0, 20.0, 30.0, 40.0, 100.0],
        labels=["0–10%", "10–20%", "20–30%", "30–40%", "40%+"],
    ).astype(str)

    df["delay_band"] = np.select(
        [
            df["delivery_delay_hours"] <= 0,
            df["delivery_delay_hours"] <= 6,
            df["delivery_delay_hours"] <= 12,
            df["delivery_delay_hours"] > 12,
        ],
        [
            "On-Time (≤0h)",
            "Slightly Late (0–6h)",
            "Late (6–12h)",
            "Very Late (>12h)",
        ],
        default="On-Time (≤0h)",
    )

    df = df.reset_index(drop=True)

    quality_report = {
        "filename": filename,
        "raw_rows": raw_rows,
        "clean_rows": len(df),
        "exact_duplicates_removed": exact_dups,
        "duplicate_order_ids_removed": order_id_dups,
        "invalid_dates_dropped": invalid_date_count,
        "invalid_returned_dropped": invalid_returned_count,
        "invalid_numeric_rows_dropped": invalid_numeric_rows,
        "numeric_coerce_issues": numeric_coerce_issues,
        "city_standardized_count": city_standardized_count,
        "missing_ratings_count": missing_ratings_count,
        "missing_ratings_pct": (missing_ratings_count / len(df)) * 100.0,
        "invalid_rating_range_cleared": invalid_rating_range,
        "max_profit_reconciliation_diff": max_profit_diff,
        "total_profit_reconciliation_diff": total_profit_diff,
        "profit_mismatch_rows": profit_mismatch_rows,
        "date_min": df["Order_Date"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order_Date"].max().strftime("%Y-%m-%d"),
    }

    return LoadResult(df=df, error=None, quality_report=quality_report)
