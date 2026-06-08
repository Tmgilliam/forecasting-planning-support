# Azure ML Deployment Guide

**Forecasting and Planning Support System**  
Dr. Tatianna Gilliam | Cloud & AI Architect

This document describes the MLOps migration path from local/GCP deployment to Azure Machine Learning — demonstrating production ML architecture thinking, not just model building.

---

## Current State (Local / GCP Path)

| Component | Implementation |
|-----------|--------------|
| Inference API | FastAPI containerized with Docker |
| Model storage | Pickle files in `models/` directory |
| Training | Local execution via `pipelines/training_pipeline.py` and notebooks |
| Batch scoring | `pipelines/batch_forecast.py` writing CSV/JSON to `outputs/` |
| Dashboard | Streamlit connecting to FastAPI |

**What works today:** End-to-end forecasting pipeline with domain-informed features, API validation, and operations dashboard. Suitable for portfolio demonstration and GCP Cloud Run deployment (same pattern as ERP AI Delay Risk).

**What's missing for enterprise production:** Centralized experiment tracking, model versioning with rollback, managed online/batch endpoints, and automated drift monitoring.

---

## Target State — Azure ML

### Azure Machine Learning Workspace

Central control plane for all ML operations:

```
rg-forecasting-planning/
├── aml-workspace-forecasting          # Azure ML Workspace
│   ├── experiments/                   # Training run history
│   ├── models/                        # Registered model versions
│   ├── endpoints/                     # Online + batch endpoints
│   └── compute/                       # Training clusters
├── stforecastingartifacts             # Blob Storage
├── kv-forecasting                     # Key Vault (secrets)
└── log-forecasting                    # Log Analytics
```

### Training Pipeline — Azure ML Pipeline

Replace local `training_pipeline.py` with an Azure ML Pipeline:

| Step | Compute | Action |
|------|---------|--------|
| 1. Data validation | CPU cluster | Validate ERP extract schema, check for missing stockout flags |
| 2. Feature engineering | CPU cluster | Run `feature_engineering.py` on order/PO history |
| 3. Demand model training | CPU cluster | Train 3-model comparison, log MAE/MAPE/RMSE/bias |
| 4. Lead time model training | CPU cluster | Train p50/p90 quantile regressors |
| 5. Model registration | — | Register best demand model + lead time model with metric tags |

```yaml
# Conceptual pipeline step
- name: train_demand_model
  compute: cpu-cluster-ds3v2
  inputs:
    order_history: ${{ inputs.erp_order_extract }}
  outputs:
    demand_model: ${{ outputs.demand_model }}
  code: forecasting/
  command: python -m pipelines.training_pipeline --version ${{ inputs.model_version }}
```

Evaluation metrics stored as model tags:

```json
{
  "mae": "4.2",
  "mape": "12.8",
  "best_model": "gradient_boosting",
  "stockout_feature_enabled": "true"
}
```

### Model Registry — Versioned Models

Azure ML Model Registry replaces local pickle files:

| Model | Versions | Tags |
|-------|----------|------|
| `demand-forecaster` | v1.0.0, v1.1.0, ... | mae, mape, best_model, trained_at |
| `lead-time-forecaster` | v1.0.0, v1.1.0, ... | p90_coverage, vendor_count |

**Rollback scenario:** If v1.1.0 degrades MAE by >15% in production monitoring, route traffic back to v1.0.0 without redeploying training code.

### Online Endpoint — Real-Time Scoring

Replace FastAPI Docker container with **Azure ML Managed Online Endpoint**:

| Current Endpoint | Azure ML Endpoint |
|------------------|-------------------|
| `POST /forecast/demand` | `demand-forecast-endpoint` deployment |
| `POST /forecast/lead-time` | `lead-time-endpoint` deployment |
| `GET /forecast/fill-rate-risk` | `fill-rate-risk-endpoint` deployment |

Benefits over self-managed FastAPI:

- Auto-scaling based on request volume
- Built-in blue/green deployment for model updates
- Integrated authentication via Entra ID
- Deployment health probes and traffic splitting

### Batch Endpoint — Scheduled Fill Rate Scoring

Replace `pipelines/batch_forecast.py` cron job with **Azure ML Batch Endpoint**:

| Schedule | Job | Output |
|----------|-----|--------|
| Daily 5:00 AM | Score all SKUs for 30-day demand + fill rate risk | Blob Storage → Power BI |

Batch scoring is the right pattern for fill rate risk — planners don't need real-time updates, they need a reliable Monday-morning report.

### Azure Blob Storage — Artifacts

| Container | Contents |
|-----------|----------|
| `training-data` | ERP order history, PO history extracts |
| `model-artifacts` | Registered model pickle files |
| `batch-outputs` | Daily forecast CSVs, fill rate risk JSON |
| `monitoring` | Feature distribution baselines for drift detection |

---

## Operational Benefits of Azure ML Path

### 1. Model Versioning

Every training run produces a registered model version with evaluation metrics as tags. Production can roll back to a prior version if a new model degrades — without emergency code changes.

### 2. Data Drift Monitoring

Detect when incoming feature distributions diverge from training data:

| Feature | Drift Signal | Action |
|---------|-------------|--------|
| `stockout_flag_prior_period` rate | Spike in stockout frequency | Retrain demand model |
| `historical_avg_lead_time_vendor` | Vendor lead times shifting | Retrain lead time model |
| `order_qty_variance_30d` | Demand volatility change | Alert planning team |

Azure ML data drift monitors compare production scoring inputs against training baseline distributions.

### 3. A/B Testing

Route 10% of API traffic to a challenger model before full deployment:

```
Production traffic → 90% → demand-forecaster v1.0.0 (champion)
                   → 10% → demand-forecaster v1.1.0 (challenger)
```

Compare MAE on held-out production actuals over 2 weeks. Promote challenger only if MAE improves without bias increase.

### 4. Experiment Tracking

Every training run logged with:

- Hyperparameters
- Feature set version
- Evaluation metrics (MAE, MAPE, RMSE, bias)
- Data snapshot hash
- Training duration and compute cost

Reproducibility is not optional in operations forecasting — planners need to trust that model changes are deliberate, not accidental.

---

## Migration Sequence

| Phase | Action | Dependency |
|-------|--------|------------|
| 1 | Create AML workspace + Blob storage | Azure subscription |
| 2 | Port training pipeline to AML Pipeline | Workspace |
| 3 | Register initial models with metric tags | Training pipeline |
| 4 | Deploy online endpoints (demand, lead time) | Registered models |
| 5 | Deploy batch endpoint (fill rate risk) | Registered models |
| 6 | Configure drift monitoring baselines | Production scoring data |
| 7 | Integrate Entra ID auth on endpoints | Entra app registration |
| 8 | Decommission self-managed FastAPI container | Endpoints validated |

---

## Cost Estimate (Approximate)

| Resource | SKU | Monthly (est.) |
|----------|-----|----------------|
| AML Workspace | Basic | ~$0 (management plane) |
| Compute cluster (training) | DS3_v2, 0-2 nodes autoscale | ~$50–150 (training days only) |
| Online endpoint | 1 instance, 2 vCPU | ~$150–300 |
| Blob Storage | 100 GB | ~$5 |
| Batch endpoint | Pay per job | ~$10–30/month |

Training compute scales to zero when not in use. Online endpoint is the primary ongoing cost driver.

---

## What This Demonstrates

This is not a "deploy sklearn to Azure" tutorial. It demonstrates:

- **Architecture thinking:** Online vs. batch endpoint selection based on use case
- **MLOps maturity:** Versioning, drift monitoring, A/B testing, rollback
- **Operations alignment:** Metrics and deployment patterns match how planning teams actually consume forecasts
- **Domain credibility:** Stockout-corrected demand features are part of the training pipeline validation step — not an afterthought
