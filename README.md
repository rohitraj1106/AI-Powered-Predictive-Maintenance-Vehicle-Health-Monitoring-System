# 🚗 AI-Powered Predictive Maintenance & Vehicle Health Monitoring System

An intelligent Streamlit web application that ingests vehicle sensor data, trains and compares multiple ML classifiers to predict failure risk, and presents results through an interactive dashboard with health scores, maintenance recommendations, explainability, alerts, and downloadable PDF reports.

## Features

- **User Authentication** — Register/login with bcrypt-hashed passwords
- **Vehicle Management** — Register and manage multiple vehicles per user
- **CSV Sensor Upload** — Upload, validate, and preprocess sensor data with full audit trail
- **Interactive Dashboard** — Line charts, distributions, correlation heatmaps, and health gauges (Plotly)
- **ML Model Training** — Train 5 classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM)
- **Model Comparison** — ROC curves, confusion matrices, auto-best selection with reasoning
- **Failure Prediction** — 3-class output with probability, confidence, and sensor deviation analysis
- **Explainable AI** — SHAP-based feature explanations with plain-language descriptions
- **Health Score** — Composite 0-100 score from sensor deviations + model probability
- **Maintenance Recommendations** — Rule-based recommendations mapped to sensor anomalies
- **Alerts & Notifications** — Threshold-based real-time alerts with dismiss/history
- **Maintenance History** — CRUD service record management with timeline view
- **Fleet Analytics** — Fleet-wide health overview with aggregate statistics
- **PDF Reports** — Downloadable per-vehicle reports via ReportLab

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Backend | Python 3.11+ |
| Database | SQLite (SQLAlchemy) |
| ML | scikit-learn, XGBoost |
| Data Processing | pandas, NumPy |
| Visualization | Plotly, Matplotlib |
| Explainability | SHAP |
| PDF Generation | ReportLab |
| Auth | bcrypt |

## Setup

### 1. Create virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate sample data

```bash
python generate_data.py
```

This creates `data/sample_sensor_data.csv` with ~500 rows of synthetic sensor readings.

### 4. Run the application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Quick Start

1. **Register** a new account on the login page
2. **Add a vehicle** (e.g., "TK-2024-001", Toyota Camry, 2022)
3. **Upload** the sample CSV from `data/sample_sensor_data.csv`
4. **View the dashboard** — see sensor visualizations and health gauge
5. **Train models** — click "Train Models" on the ML Training page
6. **Run a prediction** — get failure risk + explainability
7. **View recommendations** — see maintenance actions based on the prediction
8. **Generate a PDF** — download a full vehicle health report

## Labeling Assumption

⚠️ **Important:** Since raw sensor data typically has no failure labels, the system generates **synthetic labels** from threshold rules by default. If your CSV includes a `failure_label` column (0/1), the system will use those labels instead. The active labeling mode is clearly displayed in the UI.

Synthetic labeling rules:
- **Failure (1):** ≥3 sensors have anomaly flags active, OR any sensor is in the critical range
- **Normal (0):** Otherwise

## Project Structure

```
├── app.py              # Main entry point + auth + vehicle management
├── config.py           # Centralized configuration (thresholds, weights, etc.)
├── db.py               # SQLAlchemy models + CRUD helpers
├── utils.py            # CSV validation, formatters
├── preprocessing.py    # Data cleaning + feature engineering pipeline
├── ml_models.py        # Model training, evaluation, prediction
├── health_score.py     # Health score computation
├── recommendations.py  # Maintenance recommendation engine
├── alerts.py           # Threshold-based alert engine
├── explainability.py   # SHAP-based explanations
├── reports.py          # PDF report generation
├── generate_data.py    # Synthetic data generator
├── pages/
│   ├── 1_Dashboard.py
│   ├── 2_Upload.py
│   ├── 3_ML_Training.py
│   ├── 4_Predictions.py
│   ├── 5_Recommendations.py
│   ├── 6_History.py
│   ├── 7_Fleet.py
│   └── 8_Reports.py
├── data/               # Sample data
├── models/             # Persisted trained models
└── requirements.txt
```

## Configuration

All thresholds, weights, and magic numbers are centralized in `config.py`. Key configurable items:

- `SENSOR_THRESHOLDS` — Normal/critical ranges per sensor
- `HEALTH_SCORE_WEIGHTS` — Sensor vs. model contribution to health score
- `PRIORITY_THRESHOLDS` — Failure probability → priority mapping
- `ML_CONFIG` — Train/test split, random seed, minimum rows
- `MODEL_PARAMS` — Hyperparameters per model
- `ALERT_RULES` — Alert trigger conditions
