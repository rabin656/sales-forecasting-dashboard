import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import matplotlib.pyplot as plt

def explore_data(df: pd.DataFrame):
    print(df.head())
    print(df.describe())
    print(df.info())
    print(df.tail())

def aggregate_sales(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby('Date')['Weekly_Sales'].sum().reset_index()
    daily.set_index('Date', inplace=True)
    return daily

def decompose_series(series: pd.Series, period: int):
    decomp = seasonal_decompose(series, model='additive', period=period)
    decomp.plot()
    plt.show()

def adf_test(series: pd.Series):
    result = adfuller(series.dropna())
    print(f'ADF Statistic: {result[0]}')
    print(f'p-value: {result[1]}')
    if result[1] < 0.05:
        print("Series is stationary")
    else:
        print("Series is non-stationary")
