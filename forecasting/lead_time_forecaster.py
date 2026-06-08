"""
Lead time prediction module using quantile regression.

Why quantile regression matters
-------------------------------
Operations teams do not plan to the median (p50) lead time. They plan to a
conservative buffer — typically p90 — because missing a replenishment window
costs more than holding a few extra days of safety stock. Quantile regression
directly models the distribution tail, giving planners the "plan to this date"
number they actually use in reorder calculations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from forecasting.feature_engineering import encode_vendor_ids, engineer_lead_time_features

LEAD_TIME_FEATURE_COLUMNS = [
    "vendor_id_encoded",
    "order_qty",
    "historical_avg_lead_time_vendor",
    "historical_std_lead_time_vendor",
    "month_of_year",
    "is_quarter_end",
    "days_outstanding",
]


@dataclass
class LeadTimeForecaster:
    """
    Predict purchase order lead times using quantile regression.

    Outputs p50 (median expected) and p90 (conservative planning buffer).
    """

    reorder_cycle_days: int = 30
    _p50_model: GradientBoostingRegressor | None = field(default=None, repr=False)
    _p90_model: GradientBoostingRegressor | None = field(default=None, repr=False)
    _vendor_encoder: dict[str, int] = field(default_factory=dict, repr=False)
    _vendor_stats: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    def prepare_training_data(self, po_history: pd.DataFrame) -> pd.DataFrame:
        """Engineer lead time features from ERP purchase order history."""
        featured = engineer_lead_time_features(po_history)
        encoded, self._vendor_encoder = encode_vendor_ids(featured, self._vendor_encoder)
        return encoded.dropna(subset=["actual_lead_time_days"]).reset_index(drop=True)

    def train(self, po_history: pd.DataFrame) -> dict[str, Any]:
        """Train p50 and p90 quantile regression models."""
        df = self.prepare_training_data(po_history)
        self._vendor_stats = (
            df.groupby("vendor_id")
            .agg(
                avg_lead_time=("actual_lead_time_days", "mean"),
                std_lead_time=("actual_lead_time_days", "std"),
                po_count=("po_id", "count"),
            )
            .reset_index()
            .fillna(0.0)
        )

        x = df[LEAD_TIME_FEATURE_COLUMNS].fillna(0.0)
        y = df["actual_lead_time_days"].values

        self._p50_model = GradientBoostingRegressor(
            loss="quantile",
            alpha=0.50,
            n_estimators=100,
            max_depth=3,
            random_state=42,
        )
        self._p90_model = GradientBoostingRegressor(
            loss="quantile",
            alpha=0.90,
            n_estimators=100,
            max_depth=3,
            random_state=42,
        )

        self._p50_model.fit(x, y)
        self._p90_model.fit(x, y)

        p50_preds = self._p50_model.predict(x)
        p90_preds = self._p90_model.predict(x)
        coverage = float(np.mean(y <= p90_preds))

        return {
            "training_rows": len(df),
            "p50_mae": float(np.mean(np.abs(y - p50_preds))),
            "p90_coverage": coverage,
            "vendor_count": df["vendor_id"].nunique(),
        }

    def _build_feature_row(
        self,
        vendor_id: str,
        order_qty: int,
        month_of_year: int | None = None,
        days_outstanding: int = 0,
    ) -> pd.DataFrame:
        vendor_id = str(vendor_id)
        vendor_row = self._vendor_stats[self._vendor_stats["vendor_id"] == vendor_id]
        if vendor_row.empty:
            avg_lead = 14.0
            std_lead = 3.0
        else:
            avg_lead = float(vendor_row.iloc[0]["avg_lead_time"])
            std_lead = float(vendor_row.iloc[0]["std_lead_time"])

        month = month_of_year or pd.Timestamp.today().month
        row = pd.DataFrame(
            [
                {
                    "vendor_id": vendor_id,
                    "order_qty": order_qty,
                    "historical_avg_lead_time_vendor": avg_lead,
                    "historical_std_lead_time_vendor": std_lead,
                    "month_of_year": month,
                    "is_quarter_end": int(month in [3, 6, 9, 12]),
                    "days_outstanding": days_outstanding,
                }
            ]
        )
        encoded, _ = encode_vendor_ids(row, self._vendor_encoder)
        return encoded[LEAD_TIME_FEATURE_COLUMNS].fillna(0.0)

    def predict(
        self,
        vendor_id: str,
        order_qty: int,
        po_id: str | None = None,
        days_outstanding: int = 0,
    ) -> dict[str, Any]:
        """Predict p50 and p90 lead time for a single purchase order."""
        if self._p50_model is None or self._p90_model is None:
            raise RuntimeError("Model not trained. Call train() before predict().")

        features = self._build_feature_row(vendor_id, order_qty, days_outstanding=days_outstanding)
        p50 = float(self._p50_model.predict(features)[0])
        p90 = float(self._p90_model.predict(features)[0])
        p90 = max(p90, p50)

        return {
            "po_id": po_id or f"PO-{vendor_id}-{order_qty}",
            "vendor_id": vendor_id,
            "predicted_lead_time_p50": round(p50, 1),
            "predicted_lead_time_p90": round(p90, 1),
            "risk_flag": p90 > self.reorder_cycle_days,
        }

    def predict_batch(self, open_pos: pd.DataFrame) -> pd.DataFrame:
        """
        Score a batch of open purchase orders.

        Expected columns: po_id, vendor_id, order_qty.
        Optional: days_outstanding.
        """
        rows = []
        for _, po in open_pos.iterrows():
            days_out = int(po.get("days_outstanding", 0))
            rows.append(
                self.predict(
                    vendor_id=str(po["vendor_id"]),
                    order_qty=int(po["order_qty"]),
                    po_id=str(po["po_id"]),
                    days_outstanding=days_out,
                )
            )
        return pd.DataFrame(rows)

    def vendor_performance_summary(self) -> pd.DataFrame:
        """Return vendor-level lead time performance for dashboard display."""
        if self._vendor_stats.empty:
            return pd.DataFrame(
                columns=["vendor_id", "avg_lead_time", "p90_lead_time", "on_order_count"]
            )

        summary = self._vendor_stats.copy()
        summary["p90_lead_time"] = summary.apply(
            lambda row: self.predict(
                vendor_id=str(row["vendor_id"]),
                order_qty=100,
            )["predicted_lead_time_p90"],
            axis=1,
        )
        summary = summary.rename(columns={"po_count": "on_order_count"})
        return summary[
            ["vendor_id", "avg_lead_time", "p90_lead_time", "on_order_count"]
        ].sort_values("p90_lead_time", ascending=False)
