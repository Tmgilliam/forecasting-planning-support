# Forecasting Architecture

**Forecasting and Planning Support System**  
Dr. Tatianna Gilliam | Cloud & AI Architect

---

## System Overview

```mermaid
flowchart LR
    ERP[ERP Order & PO History] --> FE[Feature Engineering]
    FE --> DM[Demand Forecaster]
    FE --> LT[Lead Time Forecaster]
    DM --> FR[Fill Rate Risk Predictor]
    LT --> FR
    DM --> API[FastAPI Inference]
    LT --> API
    FR --> API
    API --> DASH[Streamlit Dashboard]
    API --> BATCH[Batch Scoring Pipeline]
    TRAIN[Training Pipeline] --> REG[Model Registry]
    REG --> API
```

---

## Data Sources

| Source | ERP Tables (Conceptual) | Used By |
|--------|-------------------------|---------|
| Order history | Sales orders, shipment lines | Demand forecaster |
| Purchase orders | PO header/lines, receipts | Lead time forecaster |
| Inventory position | On-hand, on-order ATP | Fill rate risk |
| Stockout events | WMS availability flags | Demand feature engineering |

---

## Demand Forecasting Pipeline

### Feature Engineering

| Feature | Purpose |
|---------|---------|
| `rolling_avg_7d/30d/90d` | Demand level by SKU |
| `day_of_week`, `month`, `quarter` | Temporal seasonality |
| `days_since_last_order` | Recency signal |
| `order_qty_variance_30d` | Demand volatility |
| `stockout_flag_prior_period` | **Demand suppression correction** |

### Model Comparison

Three models are trained and compared on every training run:

1. **Seasonal decomposition** — statsmodels baseline for stable SKUs
2. **Gradient Boosting** — primary production candidate for volatile demand
3. **ElasticNet** — interpretable linear baseline for stakeholder trust

Selection criterion: **MAE** (primary ops metric), with MAPE, RMSE, and bias reported.

### Output Schema

```
sku_id, forecast_date, predicted_demand, lower_bound, upper_bound,
model_used, confidence_level
```

---

## Lead Time Forecasting Pipeline

### Why Quantile Regression

Operations teams plan to **p90**, not p50. Missing a replenishment window costs more than holding safety stock. Quantile regression models the distribution tail directly.

### Features

| Feature | Purpose |
|---------|---------|
| `vendor_id` (encoded) | Vendor performance history |
| `order_qty` | Size effect on lead time |
| `historical_avg/std_lead_time_vendor` | Vendor baseline and reliability |
| `month_of_year` | Seasonal supplier capacity |
| `is_quarter_end` | Quarter-end demand surge |
| `days_outstanding` | In-flight PO overdue signal |

### Output Schema

```
po_id, vendor_id, predicted_lead_time_p50, predicted_lead_time_p90, risk_flag
```

---

## Fill Rate Risk Pipeline

Combines demand forecasts and inventory position to produce actionable risk scores:

| Risk Score | Action |
|------------|--------|
| ≥ 70 | Order now |
| 40–69 | Monitor |
| < 40 | No action |

Stockout history elevates risk — SKUs that recently stocked out are more likely to repeat the pattern if demand was suppressed in training data.

---

## API Layer

FastAPI service with:

- Pydantic request/response validation
- `request_id` on every response (traceability)
- Structured error responses
- Model registry integration for versioned artifacts

Consistent with ERP AI Delay Risk API patterns (same owner, same MTP codebase style).

---

## Deployment Paths

| State | Stack |
|-------|-------|
| Current (local/GCP) | Docker + FastAPI + pickle models |
| Target (Azure ML) | See [azure-ml-deployment.md](azure-ml-deployment.md) |
