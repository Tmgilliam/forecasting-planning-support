"""
Fill rate risk prediction — end-to-end pipeline from forecasts to business risk.

Combines demand forecasts, inventory position, and lead time predictions
to identify SKUs at risk of missing fill rate targets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from forecasting.demand_forecaster import DemandForecaster
from forecasting.lead_time_forecaster import LeadTimeForecaster


@dataclass
class FillRatePredictor:
    """
    Compute fill rate risk across open orders and inventory positions.

    Risk score considers projected demand vs. available supply (on-hand + on-order),
    adjusted for lead time uncertainty (p90) and recent stockout history.
    """

    demand_forecaster: DemandForecaster
    lead_time_forecaster: LeadTimeForecaster
    fill_rate_target: float = 0.95
    forecast_horizon_days: int = 30

    def _compute_risk_score(
        self,
        projected_demand: float,
        current_stock: float,
        on_order_qty: float,
        p90_lead_time: float,
        stockout_prior: int,
    ) -> float:
        """Higher score = higher fill rate risk (0-100 scale)."""
        available = current_stock + on_order_qty
        shortfall = max(0.0, projected_demand - available)
        shortfall_ratio = shortfall / max(projected_demand, 1.0)

        lead_time_pressure = min(1.0, p90_lead_time / 30.0)
        stockout_penalty = 0.15 if stockout_prior else 0.0

        raw = (shortfall_ratio * 0.60) + (lead_time_pressure * 0.25) + stockout_penalty
        return round(min(100.0, raw * 100), 1)

    def _recommended_action(self, risk_score: float) -> str:
        if risk_score >= 70:
            return "order_now"
        if risk_score >= 40:
            return "monitor"
        return "no_action"

    def assess(
        self,
        inventory: pd.DataFrame,
        open_orders: pd.DataFrame | None = None,
        sku_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Assess fill rate risk across current inventory positions.

        inventory columns: sku_id, current_stock, on_order_qty
        open_orders columns (optional): sku_id, vendor_id, order_qty
        """
        required = {"sku_id", "current_stock", "on_order_qty"}
        missing = required - set(inventory.columns)
        if missing:
            raise ValueError(f"inventory missing required columns: {sorted(missing)}")

        if sku_ids:
            inventory = inventory[inventory["sku_id"].isin(sku_ids)].copy()

        forecasts = self.demand_forecaster.forecast(
            sku_ids=inventory["sku_id"].astype(str).tolist(),
            forecast_horizon_days=self.forecast_horizon_days,
        )
        demand_by_sku = (
            forecasts.groupby("sku_id")["predicted_demand"].sum().reset_index(name="projected_demand")
        )

        merged = inventory.merge(demand_by_sku, on="sku_id", how="left")
        merged["projected_demand"] = merged["projected_demand"].fillna(0.0)

        stockout_flags: dict[str, int] = {}
        if not self.demand_forecaster._history.empty:
            history = self.demand_forecaster._history
            if "stockout_flag_prior_period" in history.columns:
                latest = (
                    history.sort_values("order_date")
                    .groupby("sku_id")
                    .tail(1)[["sku_id", "stockout_flag_prior_period"]]
                )
                stockout_flags = dict(
                    zip(latest["sku_id"], latest["stockout_flag_prior_period"], strict=False)
                )

        vendor_p90: dict[str, float] = {}
        if open_orders is not None and not open_orders.empty:
            for _, row in open_orders.iterrows():
                pred = self.lead_time_forecaster.predict(
                    vendor_id=str(row.get("vendor_id", "UNKNOWN")),
                    order_qty=int(row.get("order_qty", 100)),
                )
                vendor_p90[str(row.get("vendor_id", "UNKNOWN"))] = pred["predicted_lead_time_p90"]

        default_p90 = float(np.mean(list(vendor_p90.values()))) if vendor_p90 else 14.0

        risk_rows = []
        for _, row in merged.iterrows():
            sku = str(row["sku_id"])
            risk_score = self._compute_risk_score(
                projected_demand=float(row["projected_demand"]),
                current_stock=float(row["current_stock"]),
                on_order_qty=float(row["on_order_qty"]),
                p90_lead_time=default_p90,
                stockout_prior=int(stockout_flags.get(sku, 0)),
            )
            risk_rows.append(
                {
                    "sku_id": sku,
                    "projected_demand": round(float(row["projected_demand"]), 1),
                    "current_stock": float(row["current_stock"]),
                    "on_order_qty": float(row["on_order_qty"]),
                    "risk_score": risk_score,
                    "recommended_action": self._recommended_action(risk_score),
                    "stockout_prior_period": int(stockout_flags.get(sku, 0)),
                }
            )

        risk_df = pd.DataFrame(risk_rows).sort_values("risk_score", ascending=False)
        at_risk = risk_df[risk_df["risk_score"] >= 40]
        total = len(risk_df)

        return {
            "at_risk_count": len(at_risk),
            "risk_percentage": round((len(at_risk) / total) * 100, 1) if total else 0.0,
            "fill_rate_target": self.fill_rate_target,
            "top_10_risk_skus": risk_df.head(10).to_dict(orient="records"),
            "all_skus": risk_df.to_dict(orient="records"),
        }
