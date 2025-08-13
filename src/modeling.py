import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet

def fit_sarima(series: pd.Series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 52), steps=30):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order)
    result = model.fit(disp=False)
    forecast = result.get_forecast(steps=steps)
    return forecast.predicted_mean, forecast.conf_int()

def fit_prophet(df: pd.DataFrame, steps=30):
    df_prophet = df.reset_index().rename(columns={'Date': 'ds', 'Weekly_Sales': 'y'})
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
    m.fit(df_prophet)
    future = m.make_future_dataframe(periods=steps, freq='W')
    forecast = m.predict(future)
    return m, forecast
