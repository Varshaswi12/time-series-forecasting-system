from flask import Flask
from flask import jsonify

import joblib
import pandas as pd

import sys
sys.path.append('../src')

from forecast import recursive_forecast

app = Flask(__name__)

# Load model
model = joblib.load(
    '../models/xgboost_model.pkl'
)

# Load historical data
historical_df = pd.read_excel(
    '../data/Forecasting Case- Study.xlsx'
)

historical_df['Date'] = pd.to_datetime(
    historical_df['Date']
)


@app.route('/')
def home():

    return "Forecasting API Running Successfully"


@app.route('/forecast/<state>')
def forecast(state):

    state_df = historical_df[
        historical_df['State'] == state
    ].copy()

    if state_df.empty:

        return jsonify({
            'error': 'State not found'
        })

    state_df = (
        state_df.groupby('Date')['Total']
        .sum()
        .reset_index()
    )

    forecasts = recursive_forecast(
        model,
        state_df,
        steps=8
    )

    return jsonify({
        'state': state,
        'next_8_weeks_forecast': forecasts
    })


if __name__ == '__main__':

    app.run(debug=True)