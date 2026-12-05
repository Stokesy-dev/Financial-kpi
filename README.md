# 📊 Financial KPI Intelligence Dashboard

A Streamlit demo of time-series forecasting and multivariate anomaly detection on synthetic business data. It features classical and machine learning forecasting, interactive SHAP-based explainability waterfall charts, and combined confidence scoring for multivariate anomaly events.

---

## Open the synthetic sample dashboard

With Python 3.11, run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [the local dashboard](http://127.0.0.1:8501/). The first visit creates a synthetic SQLite sample covering 2023–2025. Use **Forecast comparison** to compare Prophet, ARIMA and Random Forest on the same daily holdout, or **Anomaly alerts** to inspect flagged dates and their confidence levels. **Overview** has daily, weekly and monthly data views. **Explainability** retains the SHAP waterfall.

Set `FINANCIAL_KPI_DEMO_DB` to a fresh file path to start a separate synthetic demo. The dashboard leaves an existing file intact and reports an unreadable file instead of replacing it. Use only synthetic datasets with this dashboard.

```text
Browser → Streamlit → SQLite synthetic transactions → forecast and anomaly models
```

## 🚀 Key Features

*   **Continuous Data Ingestion**: Dynamic SQL-based time-series aggregation (daily, weekly, monthly) over a multi-BU (E-commerce, SaaS, Enterprise Services) transaction database.
*   **Classical Time-Series Models**: Parallel fit for Facebook Prophet and ARIMA (statsmodels SARIMAX) with 95% confidence intervals and automated MAE/RMSE model comparison on a 90-day validation quarter.
*   **Tabular Machine Learning Projector**: Autoregressive Random Forest Regressor using engineered features (lags, rolling averages, calendar cycles) with recursive future forecast generation to prevent look-ahead bias.
*   **Explainable AI (SHAP Waterfall Charts)**: Detailed local SHAP waterfall attribution decomposition for future machine learning forecasts.
*   **Multivariate Anomaly Detection**:
    *   **Univariate flags**: Rolling 30-day moving Z-score checks on individual KPIs.
    *   **Multivariate flags**: Scikit-learn `IsolationForest` fitted on the daily 3D space (`Revenue`, `Cost`, `Volume`).
    *   **Combined Confidence Scores**: Assigns High (both flagged), Medium (Isolation Forest only), or Low (Z-score only) risk levels.
*   **Streamlit Interactive Visualization Dashboard**: Accented dark-themed, glassmorphic layout highlighting key KPIs, forecast projections, anomaly control rooms, and waterfall explanations.
*   **Developer CLI**: Structured diagnostics pipeline supporting data generation, model comparisons, and strict/standard/lenient anomaly summaries.

---

## 🛠️ Technology Stack

*   **Core**: Python 3.11, SQLite3, Pandas, NumPy
*   **Forecasting**: Facebook Prophet, Statsmodels (SARIMAX), Scikit-Learn
*   **Explainability**: SHAP (TreeExplainer)
*   **Visualization**: Streamlit, Plotly, Plotly Graph Objects
*   **Testing**: Pytest

---

## 📐 Architecture Overview

```mermaid
graph TD
    A[generate_synthetic_data] -->|Raw Transactions| B[(SQLite Database)]
    B -->|SQL aggregation| C[query_aggregated_metrics]
    C -->|Reindexed Metric Timeline| D[Feature Engineering Pipeline]
    
    D -->|Feature Matrix| E{Engine Modes}
    
    E -->|Forecast| F[Prophet & ARIMA SARIMAX]
    E -->|Forecast| G[Tabular Random Forest]
    E -->|Anomaly| H[Moving Univariate Z-Score]
    E -->|Anomaly| I[Multivariate Isolation Forest]
    
    G -->|Recursive Loop| J[SHAP TreeExplainer]
    H & I -->|Mapping Rules| K[Combined Confidence Scores]
    
    F & G & J -->|Projection Tab| L[Streamlit UI / CLI Output]
    K -->|Anomaly Tab| L
```

---

## 📖 CLI Usage Guidelines

The Developer CLI (`main.py`) provides commands for core backend tasks.

### 1. Database Generation & Diagnostics
Generate a fresh 3-year transactional database with injected domain-specific anomalies:
```bash
python main.py --mode generate
```

### 2. Time-Series Forecasting Projections
Fit Prophet, ARIMA, and Random Forest models on a selected BU and metric. Evaluates accuracy over the held-out quarter and projects 90 days into the future:
```bash
python main.py --mode forecast --bu saas --metric revenue
```

### 3. Anomaly Detection Pipeline
Run moving Z-scores and Isolation Forest across all metrics, printing a formatted ASCII summary table of flagged events matching a threshold:
```bash
python main.py --mode anomaly --threshold standard
```
*   `--threshold` choices: `strict` (Z > 3.5, 1% contamination), `standard` (Z > 3.0, 3% contamination), `lenient` (Z > 2.0, 5% contamination).

---

## Test

```bash
python -m pytest -q
```

The suite covers synthetic data generation, SQLite queries, feature engineering, forecasting, SHAP, anomaly detection and the dashboard’s recovery message for an invalid sample file.

### Public dashboard container

The root Dockerfile runs Streamlit on `PORT` (default 10000) and seeds synthetic data in temporary SQLite storage. Deploy it as a free Docker web service without connecting a data source or adding credentials. Forecast comparison fits the existing models on demand.
