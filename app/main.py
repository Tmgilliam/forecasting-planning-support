"""FastAPI application for Forecasting and Planning Support System."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.model_registry import ModelRegistry
from app.schemas import (
    DemandForecastRequest,
    DemandForecastResponse,
    DemandForecastRow,
    ErrorResponse,
    FillRateRiskResponse,
    FillRateRiskSku,
    HealthResponse,
    LeadTimeForecastRequest,
    LeadTimeForecastResponse,
)
from forecasting.fill_rate_predictor import FillRatePredictor
from pipelines.training_pipeline import train_all

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

_registry: ModelRegistry | None = None


def _request_id(request: Request) -> str:
    existing = getattr(request.state, "request_id", None)
    if existing:
        return existing
    generated = str(uuid.uuid4())
    request.state.request_id = generated
    return generated


def get_registry() -> ModelRegistry:
    if _registry is None or not _registry.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Forecasting models are not loaded. Run pipelines/training_pipeline.py first.",
        )
    return _registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _registry
    _registry = ModelRegistry(models_dir=MODELS_DIR)
    if not _registry.load():
        train_all()
        _registry.load()
    if _registry.is_loaded:
        _registry.fill_rate_predictor = FillRatePredictor(
            demand_forecaster=_registry.demand_forecaster,
            lead_time_forecaster=_registry.lead_time_forecaster,
        )
    yield


app = FastAPI(
    title="Forecasting and Planning Support System",
    description=(
        "Operations-informed demand forecasting, lead time prediction, and fill rate "
        "risk scoring. Built by Dr. Tatianna Gilliam, Cloud & AI Architect."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    payload = ErrorResponse(
        request_id=_request_id(request),
        error=exc.detail if isinstance(exc.detail, str) else "Request failed",
        detail=None if isinstance(exc.detail, str) else str(exc.detail),
        error_type="HTTPException",
    )
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump())


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    payload = ErrorResponse(
        request_id=_request_id(request),
        error="Validation error",
        detail=str(exc.errors()),
        error_type="RequestValidationError",
    )
    return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=payload.model_dump())


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    payload = ErrorResponse(
        request_id=_request_id(request),
        error="Internal server error",
        detail=str(exc),
        error_type=type(exc).__name__,
    )
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=payload.model_dump())


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Health check for load balancers and container orchestration."""
    status_info: dict[str, Any] = {"models_loaded": False, "demand_model": None, "lead_time_model": None}
    if _registry is not None:
        status_info = _registry.get_status()

    return HealthResponse(
        request_id=_request_id(request),
        status="healthy" if status_info["models_loaded"] else "degraded",
        service="forecasting-planning-support-api",
        models_loaded=bool(status_info["models_loaded"]),
        demand_model=status_info.get("demand_model"),
        lead_time_model=status_info.get("lead_time_model"),
    )


@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint for quick connectivity checks."""
    return {
        "status": "ok",
        "message": "Forecasting and Planning Support System API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/forecast/demand", response_model=DemandForecastResponse)
async def forecast_demand(
    payload: DemandForecastRequest,
    request: Request,
) -> DemandForecastResponse:
    """Generate demand forecasts with confidence bounds for requested SKUs."""
    registry = get_registry()
    request_id = _request_id(request)

    try:
        forecast_df = registry.demand_forecaster.forecast(
            sku_ids=payload.sku_ids,
            forecast_horizon_days=payload.forecast_horizon_days,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc

    forecasts = [
        DemandForecastRow(
            sku_id=row["sku_id"],
            forecast_date=row["forecast_date"].date(),
            predicted_demand=row["predicted_demand"],
            lower_bound=row["lower_bound"],
            upper_bound=row["upper_bound"],
            model_used=row["model_used"],
            confidence_level=row["confidence_level"],
        )
        for _, row in forecast_df.iterrows()
    ]

    model_used = forecast_df["model_used"].iloc[0] if not forecast_df.empty else "unknown"
    return DemandForecastResponse(
        request_id=request_id,
        forecast_horizon_days=payload.forecast_horizon_days,
        model_used=model_used,
        forecasts=forecasts,
        sku_count=len(payload.sku_ids),
    )


@app.post("/forecast/lead-time", response_model=LeadTimeForecastResponse)
async def forecast_lead_time(
    payload: LeadTimeForecastRequest,
    request: Request,
) -> LeadTimeForecastResponse:
    """Predict p50 and p90 lead time for a purchase order."""
    registry = get_registry()
    request_id = _request_id(request)

    try:
        result = registry.lead_time_forecaster.predict(
            vendor_id=payload.vendor_id,
            order_qty=payload.order_qty,
            po_id=payload.po_id,
            days_outstanding=payload.days_outstanding,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    risk_summary = (
        f"p90 lead time ({result['predicted_lead_time_p90']} days) exceeds reorder cycle — "
        "plan conservatively or expedite."
        if result["risk_flag"]
        else f"p90 lead time ({result['predicted_lead_time_p90']} days) within planning window."
    )

    return LeadTimeForecastResponse(
        request_id=request_id,
        po_id=result["po_id"],
        vendor_id=result["vendor_id"],
        predicted_lead_time_p50=result["predicted_lead_time_p50"],
        predicted_lead_time_p90=result["predicted_lead_time_p90"],
        risk_flag=result["risk_flag"],
        risk_summary=risk_summary,
    )


@app.get("/forecast/fill-rate-risk", response_model=FillRateRiskResponse)
async def fill_rate_risk(request: Request) -> FillRateRiskResponse:
    """Compute fill rate risk across current open orders and inventory."""
    registry = get_registry()
    request_id = _request_id(request)

    if registry.fill_rate_predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Fill rate predictor is not initialized.",
        )

    inventory_path = DATA_DIR / "inventory.csv"
    open_pos_path = DATA_DIR / "open_pos.csv"
    if not inventory_path.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Inventory data not found: {inventory_path}",
        )

    inventory = pd.read_csv(inventory_path)
    open_orders = pd.read_csv(open_pos_path) if open_pos_path.exists() else None

    summary = registry.fill_rate_predictor.assess(inventory=inventory, open_orders=open_orders)

    top_10 = [FillRateRiskSku(**row) for row in summary["top_10_risk_skus"]]
    at_risk = summary["at_risk_count"]
    risk_pct = summary["risk_percentage"]

    return FillRateRiskResponse(
        request_id=request_id,
        at_risk_count=at_risk,
        risk_percentage=risk_pct,
        fill_rate_target=summary["fill_rate_target"],
        top_10_risk_skus=top_10,
        summary=(
            f"{at_risk} SKUs ({risk_pct}%) are at elevated fill rate risk. "
            "Review top-risk items before the weekly planning call."
        ),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8002, reload=False)
