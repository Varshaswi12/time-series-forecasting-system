import pandas as pd

from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

import numpy as np


def train_validation_split(df):

    df = df.sort_values('Date')

    train_size = int(len(df) * 0.8)

    train = df.iloc[:train_size]

    validation = df.iloc[train_size:]

    print("\nTrain Shape:", train.shape)

    print("Validation Shape:", validation.shape)

    print("\nTrain Date Range:")
    print(train['Date'].min(), "to", train['Date'].max())

    print("\nValidation Date Range:")
    print(validation['Date'].min(), "to", validation['Date'].max())

    return train, validation


def train_xgboost(train_df, val_df):

    feature_columns = [
        'lag_1',
        'lag_7',
        'lag_30',
        'rolling_mean_7',
        'rolling_std_7',
        'month',
        'week',
        'year',
        'day_of_week',
        'holiday_flag'
    ]

    X_train = train_df[feature_columns]

    y_train = train_df['Total']

    X_val = val_df[feature_columns]

    y_val = val_df['Total']

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)

    rmse = np.sqrt(mean_squared_error(y_val, predictions))

    mape = np.mean(
        np.abs((y_val - predictions) / y_val)
    ) * 100

    print("\nXGBoost Results\n")

    print("MAE :", round(mae, 2))

    print("RMSE:", round(rmse, 2))

    print("MAPE:", round(mape, 2))

    return model



def train_sarima(train_df, val_df):

    train_series = train_df.groupby('Date')['Total'].sum()

    val_series = val_df.groupby('Date')['Total'].sum()

    print("\nTraining SARIMA Model...\n")

    model = SARIMAX(
        train_series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12)
    )

    fitted_model = model.fit(disp=False)

    predictions = fitted_model.forecast(
        steps=len(val_series)
    )

    mae = mean_absolute_error(val_series, predictions)

    rmse = np.sqrt(
        mean_squared_error(val_series, predictions)
    )

    mape = np.mean(
        np.abs((val_series - predictions) / val_series)
    ) * 100

    print("\nSARIMA Results\n")

    print("MAE :", round(mae, 2))

    print("RMSE:", round(rmse, 2))

    print("MAPE:", round(mape, 2))

    return fitted_model



def train_prophet(train_df, val_df):

    print("\nTraining Prophet Model...\n")

    # Aggregate sales by date
    train_prophet_df = (
        train_df.groupby('Date')['Total']
        .sum()
        .reset_index()
    )

    val_prophet_df = (
        val_df.groupby('Date')['Total']
        .sum()
        .reset_index()
    )

    # Rename columns for Prophet
    train_prophet_df.columns = ['ds', 'y']

    model = Prophet()

    model.fit(train_prophet_df)

    future = val_prophet_df[['Date']].copy()

    future.columns = ['ds']

    forecast = model.predict(future)

    predictions = forecast['yhat']

    actual = val_prophet_df['Total']

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    mape = np.mean(
        np.abs((actual - predictions) / actual)
    ) * 100

    print("\nProphet Results\n")

    print("MAE :", round(mae, 2))

    print("RMSE:", round(rmse, 2))

    print("MAPE:", round(mape, 2))

    return model
def train_lstm(train_df, val_df):

    print("\nTraining LSTM Model...\n")

    # Aggregate by date
    train_series = (
        train_df.groupby('Date')['Total']
        .sum()
        .values
    )

    val_series = (
        val_df.groupby('Date')['Total']
        .sum()
        .values
    )

    # Scaling
    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(
        train_series.reshape(-1, 1)
    )

    val_scaled = scaler.transform(
        val_series.reshape(-1, 1)
    )

    # Create sequences
    X_train = []
    y_train = []

    sequence_length = 10

    for i in range(sequence_length, len(train_scaled)):

        X_train.append(
            train_scaled[i-sequence_length:i]
        )

        y_train.append(train_scaled[i])

    X_train = np.array(X_train)

    y_train = np.array(y_train)

    # LSTM Model
    model = Sequential()

    model.add(
        LSTM(
            50,
            activation='relu',
            input_shape=(X_train.shape[1], 1)
        )
    )

    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=16,
        verbose=1
    )

    # Validation prediction
    combined = np.concatenate(
        (train_scaled[-sequence_length:], val_scaled),
        axis=0
    )

    X_val = []

    for i in range(sequence_length, len(combined)):

        X_val.append(
            combined[i-sequence_length:i]
        )

    X_val = np.array(X_val)

    predictions = model.predict(X_val)

    predictions = scaler.inverse_transform(predictions)

    actual = val_series

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    mape = np.mean(
        np.abs((actual - predictions.flatten()) / actual)
    ) * 100

    print("\nLSTM Results\n")

    print("MAE :", round(mae, 2))

    print("RMSE:", round(rmse, 2))

    print("MAPE:", round(mape, 2))

    return model
def select_best_model():

    model_results = {
        'XGBoost': 13.48,
        'SARIMA': 20.97,
        'Prophet': 31.87,
        'LSTM': 26.52
    }

    best_model = min(
        model_results,
        key=model_results.get
    )

    print("\nBest Model Selected:", best_model)

    print("\nAll Model Results:\n")

    for model, score in model_results.items():

        print(f"{model} --> MAPE: {score}")

    return best_model
def save_model(model, filename):

    joblib.dump(model, filename)

    print(f"\nModel saved successfully at: {filename}")