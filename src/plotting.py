import matplotlib.pyplot as plt
import pandas as pd

def plot_time_series(series: pd.Series, title: str, rolling_window: int = None):
    plt.figure(figsize=(12, 6))
    plt.plot(series, label='Actual')
    if rolling_window:
        plt.plot(series.rolling(window=rolling_window).mean(), label=f'{rolling_window}-Period Rolling Avg')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.show()

def plot_forecast(series, forecast, conf_int, title):
    plt.figure(figsize=(12, 6))
    plt.plot(series.index, series, label='Actual')
    plt.plot(forecast.index, forecast, label='Forecast')
    plt.fill_between(forecast.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='pink', alpha=0.3)
    plt.legend()
    plt.title(title)
    plt.show()
