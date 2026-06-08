# Case Study: Forecasting and Planning Support System

**Dr. Tatianna Gilliam** | Cloud & AI Architect | AZ-305 | AI-102 | AZ-104

---

## The Business Problem

Operations and supply chain teams make inventory and purchasing decisions based on intuition, experience, and lagging indicators. By the time a stockout is visible, it is already too late to prevent the service impact. Demand forecasting turns reactive operations into anticipatory ones.

In healthcare manufacturing, every percentage point below 100% fill rate has a direct cost: customer service escalations, production line delays, and emergency purchasing premiums. The question this project answers: **can we predict demand, lead time, and fill rate risk before the planning meeting — in a form a supply chain director can act on?**

Not a Kaggle exercise. A planning system.

---

## The Domain Credibility Argument

I did not build this model from the outside. I spent three years inside the operational system it is designed to improve — managing 98% inventory accuracy, 95% fill rate, and leading a full WMS implementation.

The features in this model were not sourced from a public dataset:

- **Stockout-corrected demand** — when inventory hits zero, recorded demand drops. ERP history understates true demand for high-velocity SKUs. A model that ignores this will systematically underforecast the SKUs where accuracy matters most.
- **Vendor lead time distributions (p90)** — operations teams do not plan to average lead time. They plan to the conservative buffer. Quantile regression gives planners the number they actually use.
- **Quarter-end demand surge** — supplier capacity tightens and customer orders accelerate at fiscal quarter boundaries. This is not seasonality from a textbook — it is a pattern I managed through three fiscal year-ends.

A generic forecasting project asks: "what columns are available?" This project asks: "what would I check on Monday morning before the planning call?"

---

## What the Models Prove

### Demand Forecaster

- Domain-informed feature engineering with stockout suppression correction
- Three-model comparison (seasonal decomposition, gradient boosting, ElasticNet) with MAE-led selection
- Business-ready output: forecast with confidence bounds, not just point estimates

### Lead Time Forecaster

- Quantile regression for operational planning (p50 median, p90 conservative buffer)
- Vendor risk scoring with reorder cycle comparison
- Plain-English risk flags for purchasing teams

### Fill Rate Risk Predictor

- End-to-end pipeline from individual SKU forecasts to business-level risk summary
- Actionable recommendations: order now / monitor / no action
- Top-10 risk SKU list for weekly planning meetings

---

## Architecture

| Layer | Technology | Why |
|-------|-----------|-----|
| Feature engineering | pandas + domain rules | Stockout correction requires business logic, not just rolling windows |
| Demand models | statsmodels + scikit-learn | Interpretable baselines + production-grade boosting |
| Lead time models | scikit-learn quantile regression | p90 output matches planner workflow |
| API | FastAPI + Pydantic | ERP integration, schema validation, request traceability |
| Dashboard | Streamlit | Supply chain director view — no model jargon |
| MLOps target | Azure ML | Model registry, drift monitoring, A/B testing (documented) |

Full architecture: [`docs/forecasting-architecture.md`](../docs/forecasting-architecture.md)  
Azure ML path: [`docs/azure-ml-deployment.md`](../docs/azure-ml-deployment.md)

---

## Distinction from Simulation Framework

| | Forecasting System | Simulation Framework |
|--|-------------------|---------------------|
| **Question** | What will demand/lead time be? | What happens if we change policy X? |
| **Method** | ML prediction from historical patterns | Monte Carlo / discrete event simulation |
| **Output** | Forecast + confidence bounds | Policy comparison under uncertainty |
| **Use case** | Weekly planning inputs | Strategic policy stress-testing |

Both are needed. They answer different questions.

---

## Interview Talk Track

**Interviewer:** *"Tell me about an ML project that demonstrates business impact."*

**Dr. Gilliam:**

*"I built a forecasting system for supply chain planning that predicts demand, lead time, and fill rate risk — grounded in three years of ERP and WMS operations experience.*

*The feature that separates this from a generic forecasting exercise is stockout demand suppression. When a SKU stocks out, ERP order history records artificially low demand — customers can't order what isn't available. If you train a model on raw order data without correcting for this, you systematically underforecast your highest-velocity SKUs — the exact items where forecast accuracy has the biggest dollar impact. I lived inside that system managing 95% fill rate. I know this pattern because I managed through it.*

*For lead time, I used quantile regression to predict p50 and p90 — because operations teams don't plan to the median. They plan to the conservative buffer. The p90 number is what goes into the reorder calculation.*

*The output isn't a Jupyter notebook. It's a FastAPI service with validated endpoints and a Streamlit dashboard designed for a supply chain director — three panels: demand forecast with reorder recommendation, vendor lead time risk, and fill rate risk summary. Every panel answers a question they actually ask on Monday morning.*

*The Azure ML deployment path — model registry, drift monitoring, A/B testing — is documented because building the model is half the job. Operating it in production is the architect's responsibility."*

---

## Results (Synthetic ERP Data — Portfolio Demo)

| Metric | Value |
|--------|-------|
| Demand model (best) | Selected by MAE across 3 candidates |
| Lead time p90 coverage | ~90% of actuals within p90 bound |
| Fill rate risk scoring | Top-10 at-risk SKUs with action recommendations |
| API endpoints | 4 production endpoints with Pydantic validation |

*Production metrics will be populated after deployment against live ERP extracts.*
