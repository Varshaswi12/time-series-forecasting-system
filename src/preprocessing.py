import pandas as pd
from feature_engineering import create_features
from train_models import train_validation_split
from train_models import train_xgboost
from train_models import train_sarima
from train_models import train_prophet
from train_models import train_lstm
from train_models import select_best_model
from train_models import save_model

def load_data(path):

    df = pd.read_excel(path)

    df['Date'] = pd.to_datetime(df['Date'])

    df = df.sort_values(['State', 'Date'])

    return df


def aggregate_weekly_sales(df):

    weekly_df = (
        df.groupby(
            ['State', pd.Grouper(key='Date', freq='W')]
        )['Total']
        .sum()
        .reset_index()
    )

    return weekly_df


def handle_missing_weeks(df):

    final_data = []

    states = df['State'].unique()

    for state in states:

        state_df = df[df['State'] == state].copy()

        state_df = state_df.set_index('Date')

        # Create complete weekly date range
        full_range = pd.date_range(
            start=state_df.index.min(),
            end=state_df.index.max(),
            freq='W'
        )

        # Reindex
        state_df = state_df.reindex(full_range)

        # Restore columns
        state_df['State'] = state

        # Fill missing sales
        state_df['Total'] = state_df['Total'].interpolate()

        state_df = state_df.reset_index()

        state_df.rename(columns={'index': 'Date'}, inplace=True)

        final_data.append(state_df)

    final_df = pd.concat(final_data)

    print("\nMissing Weeks Handled Successfully\n")

    print(final_df.head())

    print("\nFinal Shape:")
    print(final_df.shape)

    return final_df


if __name__ == "__main__":

    data_path = "data/Forecasting Case- Study.xlsx"

    df = load_data(data_path)

    weekly_df = aggregate_weekly_sales(df)

    final_df = handle_missing_weeks(weekly_df)
    featured_df = create_features(final_df)
    train_df, val_df = train_validation_split(featured_df)
    xgb_model = train_xgboost(train_df, val_df)
    sarima_model = train_sarima(train_df, val_df)
    prophet_model = train_prophet(train_df, val_df)
    lstm_model = train_lstm(train_df, val_df)
    best_model = select_best_model()
    save_model(
    xgb_model,
    'models/xgboost_model.pkl'
)