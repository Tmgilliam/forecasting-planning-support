# Design Decisions

**Forecasting and Planning Support System**  
Architecture Decision Records (ADRs)

---

## ADR-001: Stockout-Corrected Demand Features

**Status:** Accepted

**Context:** ERP order history records suppressed demand during stockout periods. High-velocity SKUs that regularly stock out appear to have declining demand in raw data.

**Decision:** Include `stockout_flag_prior_period` as a demand forecasting feature. Document the suppression mechanism in code docstrings, architecture docs, and portfolio materials.

**Consequences:**
- (+) Prevents systematic underforecasting of high-impact SKUs
- (+) Demonstrates domain credibility — feature sourced from operational experience
- (-) Requires stockout event data from WMS/ERP, not just order lines

---

## ADR-002: MAE as Primary Evaluation Metric

**Status:** Accepted

**Context:** Operations teams think in units, not percentages. A 15% MAPE on a SKU selling 10 units/week matters less than a 15% MAPE on a SKU selling 500 units/week.

**Decision:** Select best demand model by MAE. Report MAPE, RMSE, and bias for comparison.

**Consequences:**
- (+) Metric aligns with planner mental model ("how many units off?")
- (+) Bias metric catches systematic over/under forecasting
- (-) MAPE undefined for zero-demand days — handled with NaN exclusion

---

## ADR-003: Quantile Regression for Lead Time (p50/p90)

**Status:** Accepted

**Context:** Planners buffer to conservative lead times, not averages. A vendor with 10-day average and 25-day p90 requires different planning than a vendor with consistent 10-day delivery.

**Decision:** Train separate quantile regressors at p50 and p90. Flag risk when p90 exceeds reorder cycle.

**Consequences:**
- (+) Output matches operational planning practice
- (+) p90 directly usable in safety stock calculations
- (-) Two models to maintain instead of one

---

## ADR-004: scikit-learn + statsmodels (Not Deep Learning)

**Status:** Accepted

**Context:** ~50 SKUs, daily granularity, 1 year of history. Tabular features with strong domain signal.

**Decision:** Gradient Boosting + ElasticNet + seasonal decomposition. No neural networks.

**Consequences:**
- (+) Fast training on CPU, interpretable features
- (+) Consistent with ERP AI Delay Risk stack
- (-) May need re-evaluation if SKU count scales to 10,000+

---

## ADR-005: FastAPI + Streamlit (Same Pattern as ERP AI Delay Risk)

**Status:** Accepted

**Context:** MTP portfolio requires demonstrable API and business-user dashboard. Same owner, same integration patterns.

**Decision:** FastAPI for inference with Pydantic validation and `request_id` traceability. Streamlit for planning dashboard.

**Consequences:**
- (+) Consistent MTP codebase style
- (+) OpenAPI docs for ERP integration teams
- (-) Streamlit not suitable for multi-tenant production (acceptable for portfolio)

---

## ADR-006: Azure ML as Target Deployment Platform

**Status:** Accepted

**Context:** Local/GCP path proves the models. Azure ML path proves MLOps maturity for architect-level interviews.

**Decision:** Document full Azure ML migration in `docs/azure-ml-deployment.md`. Current state runs locally with pickle models.

**Consequences:**
- (+) Demonstrates platform migration thinking (GCP → Azure)
- (+) Model registry, drift monitoring, A/B testing documented
- (-) Azure ML deployment not yet implemented (documented architecture only)
