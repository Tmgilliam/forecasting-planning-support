"""Pydantic schemas for Forecasting and Planning Support System API."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class DemandForecastRequest(BaseModel):
    """Request payload for demand forecasting."""

    sku_ids: list[str] = Field(..., min_length=1, description="SKU identifiers to forecast")
    forecast_horizon_days: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Forecast horizon in days (1-180)",
    )

    @field_validator("sku_ids")
    @classmethod
    def validate_sku_ids(cls, value: list[str]) -> list[str]:
        cleaned = [sku.strip() for sku in value if sku and sku.strip()]
        if not cleaned:
            raise ValueError("sku_ids must contain at least one non-empty SKU identifier")
        return cleaned


class DemandForecastRow(BaseModel):
    sku_id: str
    forecast_date: date
    predicted_demand: float
    lower_bound: float
    upper_bound: float
    model_used: str
    confidence_level: float


class DemandForecastResponse(BaseModel):
    request_id: str
    forecast_horizon_days: int
    model_used: str
    forecasts: list[DemandForecastRow]
    sku_count: int


class LeadTimeForecastRequest(BaseModel):
    """Request payload for lead time prediction."""

    vendor_id: str = Field(..., min_length=1)
    order_qty: int = Field(..., ge=1)
    po_id: str | None = None
    days_outstanding: int = Field(default=0, ge=0)


class LeadTimeForecastResponse(BaseModel):
    request_id: str
    po_id: str
    vendor_id: str
    predicted_lead_time_p50: float
    predicted_lead_time_p90: float
    risk_flag: bool
    risk_summary: str


class FillRateRiskSku(BaseModel):
    sku_id: str
    projected_demand: float
    current_stock: float
    on_order_qty: float
    risk_score: float
    recommended_action: Literal["order_now", "monitor", "no_action"]
    stockout_prior_period: int


class FillRateRiskResponse(BaseModel):
    request_id: str
    at_risk_count: int
    risk_percentage: float
    fill_rate_target: float
    top_10_risk_skus: list[FillRateRiskSku]
    summary: str


class HealthResponse(BaseModel):
    request_id: str
    status: str
    service: str
    models_loaded: bool
    demand_model: str | None = None
    lead_time_model: str | None = None


class ErrorResponse(BaseModel):
    request_id: str
    error: str
    detail: str | None = None
    error_type: str
