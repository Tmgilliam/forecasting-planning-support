"""Shared feature engineering pipeline for ERP operational forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ensure_datetime(series: pd.Series) -> pd.Series:
    """Coerce a column to timezone-naive datetime."""
    return pd.to_datetime(series, errors="coerce").dt.tz_localize(None)


def engineer_demand_features(order_history: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer demand features from ERP order history.

    Expected columns: sku_id, order_date, order_qty, stockout_flag (optional).
    """
    required = {"sku_id", "order_date", "order_qty"}
    missing = required - set(order_history.columns)
    if missing:
        raise ValueError(f"order_history missing required columns: {sorted(missing)}")

    df = order_history.copy()
    df["order_date"] = ensure_datetime(df["order_date"])
    df = df.sort_values(["sku_id", "order_date"]).reset_index(drop=True)

    if "stockout_flag" not in df.columns:
        df["stockout_flag"] = 0

    grouped = df.groupby("sku_id", group_keys=False)

    df["rolling_avg_7d"] = grouped["order_qty"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    df["rolling_avg_30d"] = grouped["order_qty"].transform(
        lambda s: s.rolling(window=30, min_periods=1).mean()
    )
    df["rolling_avg_90d"] = grouped["order_qty"].transform(
        lambda s: s.rolling(window=90, min_periods=1).mean()
    )

    df["day_of_week"] = df["order_date"].dt.dayofweek
    df["month"] = df["order_date"].dt.month
    df["quarter"] = df["order_date"].dt.quarter

    df["days_since_last_order"] = grouped["order_date"].diff().dt.days.fillna(0)

    df["order_qty_variance_30d"] = grouped["order_qty"].transform(
        lambda s: s.rolling(window=30, min_periods=2).var()
    ).fillna(0.0)

    df["stockout_flag_prior_period"] = grouped["stockout_flag"].shift(1).fillna(0).astype(int)

    return df


def engineer_lead_time_features(po_history: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer lead time features from ERP purchase order history.

    Expected columns: po_id, vendor_id, order_date, receipt_date, order_qty.
    """
    required = {"po_id", "vendor_id", "order_date", "receipt_date", "order_qty"}
    missing = required - set(po_history.columns)
    if missing:
        raise ValueError(f"po_history missing required columns: {sorted(missing)}")

    df = po_history.copy()
    df["order_date"] = ensure_datetime(df["order_date"])
    df["receipt_date"] = ensure_datetime(df["receipt_date"])
    df["actual_lead_time_days"] = (df["receipt_date"] - df["order_date"]).dt.days.clip(lower=0)

    vendor_stats = (
        df.groupby("vendor_id")["actual_lead_time_days"]
        .agg(["mean", "std"])
        .rename(
            columns={
                "mean": "historical_avg_lead_time_vendor",
                "std": "historical_std_lead_time_vendor",
            }
        )
        .reset_index()
    )
    vendor_stats["historical_std_lead_time_vendor"] = vendor_stats[
        "historical_std_lead_time_vendor"
    ].fillna(0.0)

    df = df.merge(vendor_stats, on="vendor_id", how="left")
    df["month_of_year"] = df["order_date"].dt.month
    df["is_quarter_end"] = df["order_date"].dt.month.isin([3, 6, 9, 12]).astype(int)

    if "promised_delivery_date" in df.columns:
        df["promised_delivery_date"] = ensure_datetime(df["promised_delivery_date"])
        df["days_outstanding"] = (
            pd.Timestamp.today().normalize() - df["promised_delivery_date"]
        ).dt.days.clip(lower=0)
    else:
        df["days_outstanding"] = 0

    return df


def encode_vendor_ids(df: pd.DataFrame, vendor_encoder: dict[str, int] | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """Label-encode vendor_id for model input."""
    result = df.copy()
    if vendor_encoder is None:
        vendors = sorted(result["vendor_id"].astype(str).unique())
        vendor_encoder = {vendor: idx for idx, vendor in enumerate(vendors)}

    result["vendor_id_encoded"] = (
        result["vendor_id"].astype(str).map(vendor_encoder).fillna(-1).astype(int)
    )
    return result, vendor_encoder


def build_daily_demand_series(order_history: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order history to daily demand per SKU."""
    df = order_history.copy()
    df["order_date"] = ensure_datetime(df["order_date"]).dt.normalize()
    daily = (
        df.groupby(["sku_id", "order_date"], as_index=False)
        .agg(
            demand=("order_qty", "sum"),
            stockout_flag=("stockout_flag", "max") if "stockout_flag" in df.columns else ("order_qty", "count"),
        )
    )
    if "stockout_flag" not in df.columns:
        daily["stockout_flag"] = 0
    return daily
