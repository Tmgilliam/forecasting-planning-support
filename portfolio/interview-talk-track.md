# Interview Talk Track

**Forecasting and Planning Support System**  
Dr. Tatianna Gilliam | Cloud & AI Architect

---

## 60-Second Elevator Pitch

*"I built an operations-informed forecasting system that predicts demand, lead time, and fill rate risk for supply chain planning. It's grounded in three years managing 95% fill rate inside the ERP environment the model improves — including a stockout demand suppression feature that prevents the most common forecasting failure in inventory operations. FastAPI for inference, Streamlit for the planning dashboard, Azure ML documented for production MLOps."*

---

## "Tell me about an ML project that demonstrates business impact"

**Setup (15 sec):**
Supply chain teams make inventory decisions on lagging indicators. By the time a stockout is visible, the service impact is already happening.

**What I built (30 sec):**
Three models — demand forecasting with stockout correction, lead time quantile regression (p50/p90), and fill rate risk scoring — wrapped in a FastAPI service and a Streamlit dashboard designed for a supply chain director, not a data scientist.

**Domain credibility (20 sec):**
The stockout feature is the proof point. When inventory hits zero, ERP demand drops. Models trained on raw data underforecast high-velocity SKUs. I managed 98% inventory accuracy and 95% fill rate — I know this pattern from the floor, not from a textbook.

**Business output (15 sec):**
Monday morning dashboard: which SKUs need reordering, which vendors are running late, which items are at fill rate risk. Action labels: order now, monitor, no action.

**MLOps (10 sec):**
Azure ML deployment documented — model registry, drift monitoring, A/B testing. Building the model is half the job.

---

## "Why not use a pre-built forecasting service?"

*"Pre-built services don't know that a stockout last week means demand was suppressed, not declining. They don't know that operations plans to p90 lead time, not average. They don't output 'order now' vs. 'monitor' for a supply chain director. Domain features and business-ready output are the value — the algorithm is commodity."*

---

## "How is this different from your Delay Risk project?"

| Delay Risk | Forecasting System |
|------------|-------------------|
| Classification: will this order ship late? | Regression: what will demand/lead time be? |
| Per-order scoring at fulfillment time | Weekly planning inputs for purchasing |
| RandomForest on open order features | Multi-model demand comparison + quantile regression |

*"Delay Risk tells you which open orders are in trouble today. Forecasting tells you what to buy next week. Both use domain-informed features from the same ERP environment, but they answer different planning questions."*

---

## "How is this different from the Simulation Framework?"

*"Simulation stress-tests policies — what happens if we change safety stock from 2 weeks to 3? Forecasting predicts actual future values from historical patterns. Simulation answers 'what if we change the rule.' Forecasting answers 'what is likely to happen.' Both are needed for a complete planning capability."*

---

## Technical Deep-Dive Questions

### "Why MAE over MAPE?"

*"Planners think in units. 'We're 40 units short' is actionable. '15% MAPE' is not — especially when MAPE blows up on low-volume SKUs. I use MAE as the selection metric and report MAPE and bias for diagnostic context."*

### "Why quantile regression for lead time?"

*"Operations doesn't plan to the median. If a vendor's average lead time is 12 days but p90 is 22 days, the planner needs 22 days in the reorder calculation. Quantile regression gives that number directly instead of assuming a distribution shape."*

### "How do you handle the stockout feature in production?"

*"The WMS flags stockout events. That flag feeds into feature engineering as `stockout_flag_prior_period` — a lagged binary signal. In Azure ML, I'd monitor the stockout rate as a drift signal. If stockout frequency spikes, demand patterns shift and the model needs retraining."*

### "What's your Azure ML migration plan?"

*"Four phases: port training to AML Pipeline, register models with metric tags, deploy online endpoints for demand and lead time, batch endpoint for daily fill rate risk scoring. Drift monitoring on feature distributions. A/B testing before promoting new model versions. Documented in the project's azure-ml-deployment.md."*

---

## Questions to Ask the Interviewer

1. *"How does your planning team currently generate demand forecasts — ERP native, spreadsheet, or third-party?"*
2. *"Is fill rate a tracked KPI with executive visibility, or is it buried in operational reports?"*
3. *"Where does your ML platform sit today — Azure ML, Databricks, or still proving value with notebooks?"*
