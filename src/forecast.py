import pandas as pd
from datetime import timedelta


def recursive_forecast(model, state_df, steps=8):

    forecasts = []

    latest_data = state_df.copy()

    latest_date = latest_data['Date'].max()

    for step in range(steps):

        next_date = latest_date + timedelta(weeks=1)

        lag_1 = latest_data['Total'].iloc[-1]

        lag_7 = (
            latest_data['Total'].iloc[-7]
            if len(latest_data) >= 7
            else lag_1
        )

        lag_30 = (
            latest_data['Total'].iloc[-30]
            if len(latest_data) >= 30
            else lag_1
        )

        rolling_mean_7 = (
            latest_data['Total']
            .tail(7)
            .mean()
        )

        rolling_std_7 = (
            latest_data['Total']
            .tail(7)
            .std()
        )

        future_features = pd.DataFrame({

            'lag_1': [lag_1],

            'lag_7': [lag_7],

            'lag_30': [lag_30],

            'rolling_mean_7': [rolling_mean_7],

            'rolling_std_7': [rolling_std_7],

            'month': [next_date.month],

            'week': [next_date.isocalendar()[1]],

            'year': [next_date.year],

            'day_of_week': [next_date.weekday()],

            'holiday_flag': [
                1 if next_date.month in [11, 12]
                else 0
            ]
        })

        prediction = model.predict(future_features)[0]

        forecasts.append({
            'date': next_date.strftime('%Y-%m-%d'),
            'predicted_sales': round(
                float(prediction), 2
            )
        })

        # Add prediction back for recursion
        new_row = pd.DataFrame({
            'Date': [next_date],
            'Total': [prediction]
        })

        latest_data = pd.concat(
            [latest_data, new_row],
            ignore_index=True
        )

        latest_date = next_date

    return forecasts