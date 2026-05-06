# End-to-End Time Series Forecasting System with API

## Objective

This project is a production-style time series forecasting system built to predict the next 8 weeks of sales for each state using historical sales data.

The system:
- Trains multiple forecasting models
- Compares model performance
- Automatically selects the best model
- Serves predictions through a REST API

---

# Models Implemented

1. SARIMA
2. Facebook Prophet
3. XGBoost
4. LSTM (Deep Learning)

---

# Features Implemented

## Data Preprocessing
- Missing week handling
- Weekly sales aggregation
- Date conversion and sorting

## Feature Engineering
- Lag Features
  - lag_1
  - lag_7
  - lag_30
- Rolling Statistics
  - rolling_mean_7
  - rolling_std_7
- Date Features
  - month
  - week
  - year
  - day_of_week
- Holiday Flag

## Time Series Validation
- Chronological train-validation split
- No data leakage

---

# Model Evaluation

Models were evaluated using:
- MAE
- RMSE
- MAPE

| Model | MAPE |
|---|---|
| XGBoost | 13.48% |
| SARIMA | 20.97% |
| Prophet | 31.87% |
| LSTM | 26.25% |

Best Model Selected: XGBoost

---

# Recursive Forecasting

Implemented recursive multi-step forecasting where:
- Future predictions are recursively fed back into the model
- Dynamic lag features are generated for future weeks

---

# REST API

Built using Flask.

## API Endpoint

### Home Route

GET /

Response:

Forecasting API Running Successfully

---

### Forecast Route

GET /forecast/<state>

Example:

GET /forecast/Alabama

Returns:
- Next 8 weeks sales forecast
- JSON response

---

# Project Structure

```bash
forecasting-system/
│
├── api/
│   └── app.py
│
├── data/
│   └── Forecasting Case- Study.xlsx
│
├── models/
│   └── xgboost_model.pkl
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   └── forecast.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

# Installation

## Clone Repository

```bash
git clone <repository-link>
```

## Create Virtual Environment

```bash
python -m venv venv
```

## Activate Environment

### Windows

```bash
venv\\Scripts\\activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Training Pipeline

```bash
python src/preprocessing.py
```

---

# Run API

```bash
cd api

python app.py
```

---

# Test API

Open browser:

```bash
http://127.0.0.1:5000/forecast/Alabama
```

---

# Future Improvements

- Docker deployment
- MLflow integration
- Airflow scheduling
- Real-time retraining
- FastAPI migration
- Cloud deployment

---

# Conclusion

This project demonstrates:
- End-to-end forecasting pipeline development
- Statistical forecasting
- Machine learning forecasting
- Deep learning forecasting
- Recursive multi-step prediction
- REST API deployment
- Production-style backend architecture
