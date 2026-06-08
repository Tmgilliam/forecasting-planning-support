"""Model versioning and loading for forecasting services."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from forecasting.demand_forecaster import DemandForecaster
from forecasting.fill_rate_predictor import FillRatePredictor
from forecasting.lead_time_forecaster import LeadTimeForecaster


@dataclass
class ModelMetadata:
    """Version metadata stored alongside serialized model artifacts."""

    model_name: str
    version: str
    trained_at: str
    metrics: dict[str, Any] = field(default_factory=dict)
    feature_schema: list[str] = field(default_factory=list)


@dataclass
class ModelRegistry:
    """
    Load, save, and version forecasting models.

    Artifacts are stored as pickle bundles with companion metadata JSON files.
    """

    models_dir: Path
    demand_forecaster: DemandForecaster = field(default_factory=DemandForecaster)
    lead_time_forecaster: LeadTimeForecaster = field(default_factory=LeadTimeForecaster)
    fill_rate_predictor: FillRatePredictor | None = None
    demand_metadata: ModelMetadata | None = None
    lead_time_metadata: ModelMetadata | None = None

    def __post_init__(self) -> None:
        self.models_dir = Path(self.models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    @property
    def is_loaded(self) -> bool:
        return (
            self.demand_forecaster.best_model_name is not None
            and self.lead_time_forecaster._p50_model is not None
        )

    def _metadata_path(self, model_name: str) -> Path:
        return self.models_dir / f"{model_name}_metadata.json"

    def _artifact_path(self, model_name: str) -> Path:
        return self.models_dir / f"{model_name}.pkl"

    def save_demand_model(self, version: str, metrics: dict[str, Any]) -> Path:
        artifact = self._artifact_path("demand_forecaster")
        joblib.dump(self.demand_forecaster, artifact)
        self.demand_metadata = ModelMetadata(
            model_name="demand_forecaster",
            version=version,
            trained_at=datetime.now(timezone.utc).isoformat(),
            metrics=metrics,
            feature_schema=[
                "rolling_avg_7d",
                "rolling_avg_30d",
                "rolling_avg_90d",
                "stockout_flag_prior_period",
            ],
        )
        self._metadata_path("demand_forecaster").write_text(
            json.dumps(asdict(self.demand_metadata), indent=2),
            encoding="utf-8",
        )
        return artifact

    def save_lead_time_model(self, version: str, metrics: dict[str, Any]) -> Path:
        artifact = self._artifact_path("lead_time_forecaster")
        joblib.dump(self.lead_time_forecaster, artifact)
        self.lead_time_metadata = ModelMetadata(
            model_name="lead_time_forecaster",
            version=version,
            trained_at=datetime.now(timezone.utc).isoformat(),
            metrics=metrics,
            feature_schema=["vendor_id_encoded", "order_qty", "historical_avg_lead_time_vendor"],
        )
        self._metadata_path("lead_time_forecaster").write_text(
            json.dumps(asdict(self.lead_time_metadata), indent=2),
            encoding="utf-8",
        )
        return artifact

    def load(self) -> bool:
        """Load persisted models if artifacts exist."""
        demand_path = self._artifact_path("demand_forecaster")
        lead_time_path = self._artifact_path("lead_time_forecaster")

        if demand_path.exists():
            self.demand_forecaster = joblib.load(demand_path)
            meta_path = self._metadata_path("demand_forecaster")
            if meta_path.exists():
                self.demand_metadata = ModelMetadata(**json.loads(meta_path.read_text(encoding="utf-8")))

        if lead_time_path.exists():
            self.lead_time_forecaster = joblib.load(lead_time_path)
            meta_path = self._metadata_path("lead_time_forecaster")
            if meta_path.exists():
                self.lead_time_metadata = ModelMetadata(**json.loads(meta_path.read_text(encoding="utf-8")))

        if self.is_loaded:
            self.fill_rate_predictor = FillRatePredictor(
                demand_forecaster=self.demand_forecaster,
                lead_time_forecaster=self.lead_time_forecaster,
            )
            return True
        return False

    def get_status(self) -> dict[str, Any]:
        return {
            "models_loaded": self.is_loaded,
            "demand_model": self.demand_forecaster.best_model_name,
            "lead_time_model": "quantile_regression" if self.lead_time_forecaster._p50_model else None,
            "demand_version": self.demand_metadata.version if self.demand_metadata else None,
            "lead_time_version": self.lead_time_metadata.version if self.lead_time_metadata else None,
        }
