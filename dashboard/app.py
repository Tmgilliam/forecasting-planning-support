"""
Planning Operations Dashboard — Forecasting and Planning Support System.

Designed for supply chain directors: every panel answers a Monday-morning
planning question without model jargon.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

API_URL = os.getenv("API_URL", "http://127.0.0.1:8002").rstrip("/")
DATA_DIR = _ROOT / "data"

APP_TITLE = "Forecasting & Planning Support"
st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="📦")


def _api_get(path: str) -> dict:
    response = requests.get(f"{API_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def _api_post(path: str, payload: dict) -> dict:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def _load_inventory() -> pd.DataFrame:
    path = DATA_DIR / "inventory.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=["sku_id", "current_stock", "on_order_qty"])


def _load_open_pos() -> pd.DataFrame:
    path = DATA_DIR / "open_pos.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _action_label(action: str) -> str:
    labels = {
        "order_now": "Order Now",
        "monitor": "Monitor",
        "no_action": "No Action",
    }
    return labels.get(action, action.replace("_", " ").title())


def _render_demand_panel() -> None:
    st.subheader("Demand Forecast View")
    st.caption("What demand should we plan for — and do we have enough stock?")

    inventory = _load_inventory()
    sku_options = sorted(inventory["sku_id"].astype(str).unique().tolist()) if not inventory.empty else []
    default_skus = sku_options[:5] if sku_options else ["SKU0001"]

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        selected_sku = st.selectbox("Select SKU", options=sku_options or default_skus, index=0)
    with col2:
        horizon = st.selectbox("Forecast horizon", options=[30, 60, 90], index=0)
    with col3:
        run_forecast = st.button("Refresh Forecast", type="primary")

    if run_forecast or "demand_cache" not in st.session_state:
        try:
            result = _api_post(
                "/forecast/demand",
                {"sku_ids": [selected_sku], "forecast_horizon_days": horizon},
            )
            st.session_state.demand_cache = result
        except requests.RequestException as exc:
            st.error(f"Unable to load demand forecast. Is the API running at {API_URL}? ({exc})")
            return

    result = st.session_state.get("demand_cache")
    if not result:
        st.info("Select a SKU and click Refresh Forecast.")
        return

    forecast_df = pd.DataFrame(result["forecasts"])
    if forecast_df.empty:
        st.warning("No forecast data returned.")
        return

    forecast_df["forecast_date"] = pd.to_datetime(forecast_df["forecast_date"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=forecast_df["forecast_date"],
            y=forecast_df["upper_bound"],
            fill=None,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["forecast_date"],
            y=forecast_df["lower_bound"],
            fill="tonexty",
            mode="lines",
            line=dict(width=0),
            name="Confidence Band",
            fillcolor="rgba(59, 130, 246, 0.15)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["forecast_date"],
            y=forecast_df["predicted_demand"],
            mode="lines+markers",
            name="Forecasted Demand",
            line=dict(color="#2563eb", width=2),
        )
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Date",
        yaxis_title="Units",
        legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, use_container_width=True)

    inv_row = inventory[inventory["sku_id"].astype(str) == selected_sku]
    current_stock = float(inv_row.iloc[0]["current_stock"]) if not inv_row.empty else 0.0
    on_order = float(inv_row.iloc[0]["on_order_qty"]) if not inv_row.empty else 0.0
    projected_demand = float(forecast_df["predicted_demand"].sum())
    available = current_stock + on_order

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Stock", f"{current_stock:,.0f}")
    m2.metric("On Order", f"{on_order:,.0f}")
    m3.metric(f"{horizon}-Day Forecast", f"{projected_demand:,.0f}")
    m4.metric("Available Supply", f"{available:,.0f}")

    if projected_demand > available:
        shortfall = projected_demand - available
        st.error(
            f"**Reorder needed.** Projected demand exceeds available supply by "
            f"**{shortfall:,.0f} units** over the next {horizon} days."
        )
    else:
        buffer = available - projected_demand
        st.success(
            f"**Stock position OK.** Available supply covers forecast with "
            f"**{buffer:,.0f} units** of buffer."
        )

    st.caption(
        f"Model: {result.get('model_used', 'n/a')} | "
        "Forecasts account for stockout-corrected demand — suppressed orders during "
        "prior stockouts are not treated as true demand decline."
    )


def _render_lead_time_panel() -> None:
    st.subheader("Lead Time Risk View")
    st.caption("Which vendors are running late — and which POs need attention?")

    open_pos = _load_open_pos()
    if open_pos.empty:
        st.warning("No open purchase order data available.")
        return

    vendor_summary: dict[str, dict] = {}
    at_risk_pos = []

    for _, po in open_pos.iterrows():
        try:
            result = _api_post(
                "/forecast/lead-time",
                {
                    "vendor_id": str(po["vendor_id"]),
                    "order_qty": int(po["order_qty"]),
                    "po_id": str(po["po_id"]),
                    "days_outstanding": int(po.get("days_outstanding", 0)),
                },
            )
        except requests.RequestException:
            continue

        vendor = result["vendor_id"]
        if vendor not in vendor_summary:
            vendor_summary[vendor] = {
                "vendor_id": vendor,
                "lead_times": [],
                "p90_times": [],
                "on_order_count": 0,
            }
        vendor_summary[vendor]["lead_times"].append(result["predicted_lead_time_p50"])
        vendor_summary[vendor]["p90_times"].append(result["predicted_lead_time_p90"])
        vendor_summary[vendor]["on_order_count"] += 1

        promised = po.get("promised_delivery_date")
        if promised and result["predicted_lead_time_p90"] > 0:
            days_since_order = int(po.get("days_outstanding", 0))
            if result["risk_flag"] or days_since_order > result["predicted_lead_time_p90"]:
                at_risk_pos.append(
                    {
                        "po_id": result["po_id"],
                        "vendor_id": vendor,
                        "p90_lead_time": result["predicted_lead_time_p90"],
                        "days_outstanding": days_since_order,
                        "risk_flag": result["risk_flag"],
                    }
                )

    if not vendor_summary:
        st.error(f"Unable to score lead times. Is the API running at {API_URL}?")
        return

    vendor_df = pd.DataFrame(
        [
            {
                "Vendor": v["vendor_id"],
                "Avg Lead Time (days)": round(sum(v["lead_times"]) / len(v["lead_times"]), 1),
                "P90 Lead Time (days)": round(sum(v["p90_times"]) / len(v["p90_times"]), 1),
                "Open POs": v["on_order_count"],
            }
            for v in vendor_summary.values()
        ]
    ).sort_values("P90 Lead Time (days)", ascending=False)

    st.dataframe(vendor_df, use_container_width=True, hide_index=True)

    elevated_vendors = vendor_df[vendor_df["P90 Lead Time (days)"] > 21]
    vendor_count = len(elevated_vendors)
    if vendor_count:
        st.warning(
            f"**{vendor_count} vendor{'s' if vendor_count != 1 else ''}** showing elevated "
            "lead time risk this month. Operations teams plan to p90, not average — "
            "use the conservative column for replenishment timing."
        )
    else:
        st.success("Vendor lead times are within normal planning windows.")

    if at_risk_pos:
        st.markdown("**At-Risk Purchase Orders**")
        risk_df = pd.DataFrame(at_risk_pos).sort_values("days_outstanding", ascending=False)
        st.dataframe(risk_df, use_container_width=True, hide_index=True)
    else:
        st.info("No open POs currently flagged as at-risk.")


def _render_fill_rate_panel() -> None:
    st.subheader("Fill Rate Risk Summary")
    st.caption("Which SKUs are most likely to miss our fill rate target this week?")

    try:
        result = _api_get("/forecast/fill-rate-risk")
    except requests.RequestException as exc:
        st.error(f"Unable to load fill rate risk. Is the API running at {API_URL}? ({exc})")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("At-Risk SKUs", f"{result['at_risk_count']:,}")
    c2.metric("Risk Percentage", f"{result['risk_percentage']:.1f}%")
    c3.metric("Fill Rate Target", f"{result['fill_rate_target'] * 100:.0f}%")

    st.info(result.get("summary", ""))

    top_10 = pd.DataFrame(result.get("top_10_risk_skus", []))
    if top_10.empty:
        st.success("No SKUs currently at elevated fill rate risk.")
        return

    top_10["Recommended Action"] = top_10["recommended_action"].map(_action_label)
    display_cols = [
        "sku_id",
        "risk_score",
        "projected_demand",
        "current_stock",
        "on_order_qty",
        "stockout_prior_period",
        "Recommended Action",
    ]
    st.dataframe(
        top_10[display_cols].rename(
            columns={
                "sku_id": "SKU",
                "risk_score": "Risk Score",
                "projected_demand": "30-Day Demand",
                "current_stock": "On Hand",
                "on_order_qty": "On Order",
                "stockout_prior_period": "Prior Stockout",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    order_now = top_10[top_10["recommended_action"] == "order_now"]
    if not order_now.empty:
        st.error(
            f"**{len(order_now)} SKU(s) need immediate ordering** to protect fill rate targets."
        )


def main() -> None:
    st.title(APP_TITLE)
    st.markdown(
        "Operations-informed forecasting for supply chain planning. "
        "Built by **Dr. Tatianna Gilliam**, Cloud & AI Architect."
    )

    try:
        health = _api_get("/health")
        status_color = "🟢" if health.get("models_loaded") else "🟡"
        st.caption(
            f"{status_color} API status: {health.get('status', 'unknown')} | "
            f"Demand model: {health.get('demand_model', 'n/a')}"
        )
    except requests.RequestException:
        st.caption(f"🔴 API not reachable at {API_URL} — start with `uvicorn app.main:app --port 8002`")

    tab1, tab2, tab3 = st.tabs(
        ["📈 Demand Forecast", "🚚 Lead Time Risk", "✅ Fill Rate Risk"]
    )

    with tab1:
        _render_demand_panel()
    with tab2:
        _render_lead_time_panel()
    with tab3:
        _render_fill_rate_panel()


if __name__ == "__main__":
    main()
