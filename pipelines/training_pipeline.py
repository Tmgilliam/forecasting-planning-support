"""Model training orchestration for demand and lead time forecasting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.model_registry import ModelRegistry
from forecasting.demand_forecaster import DemandForecaster
from forecasting.lead_time_forecaster import LeadTimeForecaster
from pipelines.generate_sample_data import write_all

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def train_all(version: str = "1.0.0", regenerate_data: bool = False) -> dict:
    """Train demand and lead time models and persist to model registry."""
    if regenerate_data or not (DATA_DIR / "order_history.csv").exists():
        write_all()

    order_history = pd.read_csv(DATA_DIR / "order_history.csv", parse_dates=["order_date"])
    po_history = pd.read_csv(
        DATA_DIR / "po_history.csv",
        parse_dates=["order_date", "receipt_date", "promised_delivery_date"],
    )

    demand = DemandForecaster()
    demand_metrics = demand.train(order_history)

    lead_time = LeadTimeForecaster()
    lead_time_metrics = lead_time.train(po_history)

    registry = ModelRegistry(models_dir=MODELS_DIR)
    registry.demand_forecaster = demand
    registry.lead_time_forecaster = lead_time
    registry.save_demand_model(version=version, metrics=demand_metrics)
    registry.save_lead_time_model(version=version, metrics=lead_time_metrics)

    return {
        "version": version,
        "demand": demand_metrics,
        "lead_time": lead_time_metrics,
        "models_dir": str(MODELS_DIR),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train forecasting models")
    parser.add_argument("--version", default="1.0.0", help="Model version tag")
    parser.add_argument("--regenerate-data", action="store_true", help="Regenerate sample ERP data")
    args = parser.parse_args()

    result = train_all(version=args.version, regenerate_data=args.regenerate_data)
    print("Training complete:")
    print(f"  Demand best model: {result['demand']['best_model']}")
    print(f"  Lead time vendors: {result['lead_time']['vendor_count']}")
    print(f"  Artifacts: {result['models_dir']}")


if __name__ == "__main__":
    main()
