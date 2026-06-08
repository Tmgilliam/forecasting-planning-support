# Forecasting and Planning Support System

**MTP Project** | Dr. Tatianna Gilliam, Cloud & AI Architect (AZ-305 | AI-102 | AZ-104)

Operations-informed demand forecasting, lead time prediction, and fill rate risk scoring — built from three years inside the ERP and WMS environment this system is designed to improve.

> **Distinction from Simulation Framework:** The Simulation Framework stress-tests planning policies under uncertainty. This project predicts actual future values — demand, lead time, fill rate — using historical patterns and ML. Different problem. Different proof.

---

## What This Proves

| Capability | Location | Business Value |
|------------|----------|----------------|
| Demand forecasting with stockout correction | `forecasting/demand_forecaster.py` | Prevents underforecasting high-velocity SKUs that regularly stock out |
| Lead time quantile regression (p50/p90) | `forecasting/lead_time_forecaster.py` | Plans to the number operations actually uses — not the median |
| Fill rate risk pipeline | `forecasting/fill_rate_predictor.py` | End-to-end from forecasts to Monday-morning action list |
| Production API | `app/main.py` | ERP-integrable inference with Pydantic validation |
| Planning dashboard | `dashboard/app.py` | Supply chain director view — no model jargon |
| Azure ML deployment path | `docs/azure-ml-deployment.md` | MLOps architecture thinking |

---

## Quick Start

```powershell
cd MTP-Projects/forecasting-planning-support
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate sample ERP data and train models
python pipelines/generate_sample_data.py
python pipelines/training_pipeline.py

# Start API (port 8002)
uvicorn app.main:app --host 0.0.0.0 --port 8002

# Start dashboard (separate terminal)
streamlit run dashboard/app.py
```

API docs: http://127.0.0.1:8002/docs

---

## Project Structure

```
forecasting-planning-support/
├── README.md
├── app/
│   ├── main.py                      # FastAPI application
│   ├── schemas.py
│   └── model_registry.py            # Model versioning and loading
├── forecasting/
│   ├── demand_forecaster.py         # Demand prediction model
│   ├── lead_time_forecaster.py      # Lead time prediction model
│   ├── fill_rate_predictor.py       # Fill rate risk prediction
│   └── feature_engineering.py       # Shared feature pipeline
├── pipelines/
│   ├── training_pipeline.py         # Model training orchestration
│   └── batch_forecast.py            # Scheduled batch scoring
├── notebooks/
│   ├── 01_eda_demand.ipynb
│   ├── 02_eda_lead_time.ipynb
│   └── 03_model_evaluation.ipynb
├── dashboard/
│   └── app.py                       # Streamlit planning dashboard
├── docs/
│   ├── forecasting-architecture.md
│   ├── azure-ml-deployment.md
│   └── design-decisions.md
└── portfolio/
    ├── case-study.md
    ├── interview-talk-track.md
    └── resume-bullets.md
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health and model status |
| `POST` | `/forecast/demand` | Demand forecast with confidence bounds |
| `POST` | `/forecast/lead-time` | p50/p90 lead time prediction + risk flag |
| `GET` | `/forecast/fill-rate-risk` | Fill rate risk summary across inventory |
| `GET` | `/docs` | OpenAPI documentation |

All responses include `request_id` for traceability.

---

## Domain Credibility — Stockout Demand Suppression

When inventory hits zero, recorded demand drops because customers cannot order unavailable SKUs. ERP order history therefore understates true demand during stockout periods. The `stockout_flag_prior_period` feature captures this suppression signal.

A model trained without this correction will systematically underforecast the SKUs where accurate forecasting matters most. This feature was not sourced from a Kaggle dataset — it was sourced from three years of managing 98% inventory accuracy and 95% fill rate inside the system this model improves.

---

## Portfolio Materials

- [Case Study](portfolio/case-study.md)
- [Interview Talk Track](portfolio/interview-talk-track.md)
- [Resume Bullets](portfolio/resume-bullets.md)

---

## Related MTP Projects

- **ERP AI Delay Risk** — Predicts shipment delay risk for open orders (classification)
- **Simulation Framework** — Stress-tests planning policies under uncertainty (simulation)
