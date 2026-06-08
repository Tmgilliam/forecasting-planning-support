"""
Demand forecasting module grounded in ERP operational data patterns.

Domain credibility — stockout demand suppression
------------------------------------------------
When inventory hits zero, recorded demand drops because customers cannot
place orders for unavailable SKUs. ERP order history therefore understates
true demand during stockout periods. The ``stockout_flag_prior_period``
feature captures this suppression signal: if a SKU stocked out in the prior
period, the model learns that observed demand was artificially low.

A model trained without correcting for demand suppression will systematically
underforecast high-velocity SKUs that regularly stock out — the exact SKUs
where accurate forecasting has the highest business impact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose

from forecasting.feature_engineering import build_daily_demand_series, engineer_demand_features

DEMAND_FEATURE_COLUMNS = [
    "rolling_avg_7d",
    "rolling_avg_30d",
    "rolling_avg_90d",
    "day_of_week",
    "month",
    "quarter",
    "days_since_last_order",
    "order_qty_variance_30d",
    "stockout_flag_prior_period",
]


@dataclass
class ModelEvaluation:
    """Evaluation metrics for a single demand model."""

    model_name: str
    mae: float
    mape: float
    rmse: float
    bias: float


@dataclass
class DemandForecaster:
    """
    Demand prediction using ERP order history with domain-informed features.

    Trains and compares three approaches:
    1. Seasonal decomposition baseline (statsmodels)
    2. Gradient Boosting (scikit-learn)
    3. ElasticNet linear baseline with engineered features
    """

    confidence_level: float = 0.90
    best_model_name: str | None = None
    evaluations: list[ModelEvaluation] = field(default_factory=list)
    _gb_model: GradientBoostingRegressor | None = field(default=None, repr=False)
    _elastic_model: ElasticNet | None = field(default=None, repr=False)
    _seasonal_baselines: dict[str, dict[str, float]] = field(default_factory=dict, repr=False)
    _residual_std: float = field(default=0.0, repr=False)
    _history: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    def prepare_training_data(self, order_history: pd.DataFrame) -> pd.DataFrame:
        """Engineer features and aggregate to daily demand per SKU."""
        daily = build_daily_demand_series(order_history)
        daily = daily.rename(columns={"demand": "order_qty"})
        featured = engineer_demand_features(daily)
        return featured.dropna(subset=["order_qty"]).reset_index(drop=True)

    def _compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> ModelEvaluation:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        bias = float(np.mean(y_pred - y_true))
        nonzero = np.where(y_true != 0, y_true, np.nan)
        mape = float(np.nanmean(np.abs((y_true - y_pred) / nonzero)) * 100)
        return ModelEvaluation(model_name=model_name, mae=mae, mape=mape, rmse=rmse, bias=bias)

    def _fit_seasonal_baselines(self, df: pd.DataFrame) -> None:
        """Fit per-SKU seasonal decomposition baselines on daily demand."""
        self._seasonal_baselines = {}
        for sku_id, sku_df in df.groupby("sku_id"):
            series = (
                sku_df.sort_values("order_date")
                .set_index("order_date")["order_qty"]
                .asfreq("D", fill_value=0)
            )
            if len(series) < 14:
                self._seasonal_baselines[str(sku_id)] = {
                    "level": float(series.mean()),
                    "trend_slope": 0.0,
                    "weekly_pattern": {i: 1.0 for i in range(7)},
                }
                continue

            try:
                decomposition = seasonal_decompose(
                    series,
                    model="additive",
                    period=7,
                    extrapolate_trend="freq",
                )
                trend = decomposition.trend.dropna()
                slope = 0.0
                if len(trend) >= 2:
                    slope = float((trend.iloc[-1] - trend.iloc[0]) / max(len(trend) - 1, 1))

                weekly = series.groupby(series.index.dayofweek).mean()
                weekly_pattern = {
                    int(day): float(weekly.get(day, series.mean()) / max(series.mean(), 1.0))
                    for day in range(7)
                }
                self._seasonal_baselines[str(sku_id)] = {
                    "level": float(series.tail(30).mean()),
                    "trend_slope": slope,
                    "weekly_pattern": weekly_pattern,
                }
            except Exception:
                self._seasonal_baselines[str(sku_id)] = {
                    "level": float(series.mean()),
                    "trend_slope": 0.0,
                    "weekly_pattern": {i: 1.0 for i in range(7)},
                }

    def _predict_seasonal(self, sku_id: str, forecast_dates: pd.DatetimeIndex) -> np.ndarray:
        baseline = self._seasonal_baselines.get(
            str(sku_id),
            {"level": 0.0, "trend_slope": 0.0, "weekly_pattern": {i: 1.0 for i in range(7)}},
        )
        level = baseline["level"]
        slope = baseline["trend_slope"]
        weekly = baseline["weekly_pattern"]
        predictions = []
        for idx, date in enumerate(forecast_dates):
            dow = int(date.dayofweek)
            seasonal_factor = weekly.get(dow, 1.0)
            predictions.append(max(0.0, (level + slope * (idx + 1)) * seasonal_factor))
        return np.asarray(predictions, dtype=float)

    def train(self, order_history: pd.DataFrame, test_fraction: float = 0.2) -> dict[str, Any]:
        """
        Train and compare all three demand models.

        Returns evaluation summary with best model selected by MAE.
        """
        df = self.prepare_training_data(order_history)
        self._history = df.copy()

        split_idx = int(len(df) * (1 - test_fraction))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()

        self._fit_seasonal_baselines(train_df)

        seasonal_preds = []
        for _, row in test_df.iterrows():
            pred = self._predict_seasonal(
                str(row["sku_id"]),
                pd.DatetimeIndex([row["order_date"]]),
            )[0]
            seasonal_preds.append(pred)
        seasonal_eval = self._compute_metrics(
            test_df["order_qty"].values,
            np.asarray(seasonal_preds),
            "seasonal_decomposition",
        )

        x_train = train_df[DEMAND_FEATURE_COLUMNS].fillna(0.0)
        x_test = test_df[DEMAND_FEATURE_COLUMNS].fillna(0.0)
        y_train = train_df["order_qty"].values
        y_test = test_df["order_qty"].values

        self._gb_model = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            random_state=42,
        )
        self._gb_model.fit(x_train, y_train)
        gb_preds = self._gb_model.predict(x_test)
        gb_eval = self._compute_metrics(y_test, gb_preds, "gradient_boosting")

        self._elastic_model = ElasticNet(alpha=0.05, l1_ratio=0.5, max_iter=5000, random_state=42)
        self._elastic_model.fit(x_train, y_train)
        elastic_preds = self._elastic_model.predict(x_test)
        elastic_eval = self._compute_metrics(y_test, elastic_preds, "elastic_net")

        self.evaluations = [seasonal_eval, gb_eval, elastic_eval]
        self.best_model_name = min(self.evaluations, key=lambda e: e.mae).model_name

        best_preds = {
            "seasonal_decomposition": seasonal_preds,
            "gradient_boosting": gb_preds,
            "elastic_net": elastic_preds,
        }[self.best_model_name]
        residuals = np.asarray(y_test) - np.asarray(best_preds)
        self._residual_std = float(np.std(residuals)) if len(residuals) else 0.0

        return {
            "best_model": self.best_model_name,
            "evaluations": [eval_.__dict__ for eval_ in self.evaluations],
            "training_rows": len(train_df),
            "test_rows": len(test_df),
        }

    def _latest_feature_row(self, sku_id: str, forecast_date: pd.Timestamp) -> pd.Series:
        sku_history = self._history[self._history["sku_id"] == sku_id].copy()
        if sku_history.empty:
            return pd.Series({col: 0.0 for col in DEMAND_FEATURE_COLUMNS})

        last_row = sku_history.sort_values("order_date").iloc[-1].copy()
        last_row["order_date"] = forecast_date
        last_row["day_of_week"] = forecast_date.dayofweek
        last_row["month"] = forecast_date.month
        last_row["quarter"] = forecast_date.quarter
        last_row["days_since_last_order"] = max(
            0,
            (forecast_date - sku_history["order_date"].max()).days,
        )
        features = last_row[DEMAND_FEATURE_COLUMNS].astype(float).fillna(0.0)
        return features

    def _predict_point(self, sku_id: str, forecast_date: pd.Timestamp) -> tuple[float, str]:
        model_name = self.best_model_name or "gradient_boosting"

        if model_name == "seasonal_decomposition":
            pred = self._predict_seasonal(str(sku_id), pd.DatetimeIndex([forecast_date]))[0]
            return pred, model_name

        feature_row = self._latest_feature_row(sku_id, forecast_date)
        x = pd.DataFrame([feature_row], columns=DEMAND_FEATURE_COLUMNS)

        if model_name == "elastic_net" and self._elastic_model is not None:
            pred = float(self._elastic_model.predict(x)[0])
            return max(0.0, pred), model_name

        if self._gb_model is not None:
            pred = float(self._gb_model.predict(x)[0])
            return max(0.0, pred), model_name

        pred = self._predict_seasonal(str(sku_id), pd.DatetimeIndex([forecast_date]))[0]
        return pred, "seasonal_decomposition"

    def forecast(
        self,
        sku_ids: list[str],
        forecast_horizon_days: int,
        start_date: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Generate demand forecasts with confidence bounds.

        Returns forecast_df with columns:
        sku_id, forecast_date, predicted_demand, lower_bound, upper_bound,
        model_used, confidence_level
        """
        if not sku_ids:
            raise ValueError("sku_ids must be non-empty")
        if not (1 <= forecast_horizon_days <= 180):
            raise ValueError("forecast_horizon_days must be between 1 and 180")

        if self.best_model_name is None:
            raise RuntimeError("Model not trained. Call train() before forecast().")

        start = start_date or pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
        z_score = 1.645 if self.confidence_level >= 0.90 else 1.96

        rows: list[dict[str, Any]] = []
        for sku_id in sku_ids:
            for day_offset in range(forecast_horizon_days):
                forecast_date = start + pd.Timedelta(days=day_offset)
                predicted, model_used = self._predict_point(sku_id, forecast_date)
                margin = z_score * self._residual_std
                rows.append(
                    {
                        "sku_id": sku_id,
                        "forecast_date": forecast_date,
                        "predicted_demand": round(predicted, 2),
                        "lower_bound": round(max(0.0, predicted - margin), 2),
                        "upper_bound": round(predicted + margin, 2),
                        "model_used": model_used,
                        "confidence_level": self.confidence_level,
                    }
                )

        return pd.DataFrame(rows)

    def evaluate(self) -> list[dict[str, Any]]:
        """Return stored evaluation metrics from the most recent train() call."""
        return [eval_.__dict__ for eval_ in self.evaluations]
