"""Scheduled batch scoring for demand forecasts and fill rate risk."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.model_registry import ModelRegistry
from forecasting.fill_rate_predictor import FillRatePredictor
from pipelines.training_pipeline import train_all

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


def run_batch(horizon_days: int = 30, auto_train: bool = True) -> dict:
    """Run batch demand forecast and fill rate risk scoring."""
    registry = ModelRegistry(models_dir=MODELS_DIR)
    if not registry.load() and auto_train:
        train_all()
        registry.load()

    if not registry.is_loaded:
        raise RuntimeError("Models are not loaded and auto_train is disabled.")

    inventory = pd.read_csv(DATA_DIR / "inventory.csv")
    open_pos = pd.read_csv(DATA_DIR / "open_pos.csv")
    sku_ids = inventory["sku_id"].astype(str).tolist()

    forecast_df = registry.demand_forecaster.forecast(
        sku_ids=sku_ids,
        forecast_horizon_days=horizon_days,
    )

    fill_rate = FillRatePredictor(
        demand_forecaster=registry.demand_forecaster,
        lead_time_forecaster=registry.lead_time_forecaster,
        forecast_horizon_days=horizon_days,
    )
    risk_summary = fill_rate.assess(inventory=inventory, open_orders=open_pos)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    forecast_path = OUTPUT_DIR / f"demand_forecast_{timestamp}.csv"
    risk_path = OUTPUT_DIR / f"fill_rate_risk_{timestamp}.json"

    forecast_df.to_csv(forecast_path, index=False)
    risk_path.write_text(json.dumps(risk_summary, indent=2), encoding="utf-8")

    return {
        "forecast_rows": len(forecast_df),
        "forecast_path": str(forecast_path),
        "risk_path": str(risk_path),
        "at_risk_count": risk_summary["at_risk_count"],
        "risk_percentage": risk_summary["risk_percentage"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch forecast scoring")
    parser.add_argument("--horizon-days", type=int, default=30)
    parser.add_argument("--no-auto-train", action="store_true")
    args = parser.parse_args()

    result = run_batch(horizon_days=args.horizon_days, auto_train=not args.no_auto_train)
    print("Batch scoring complete:")
    for key, value in result.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
