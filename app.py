import streamlit as st
import pandas as pd
from src.data_loader import load_data
from src.eda import aggregate_sales, adf_test, decompose_series
from src.modeling import fit_sarima, fit_prophet
from src.plotting import plot_time_series, plot_forecast

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")
st.title("📈 Sales Forecasting Dashboard")

# File upload
uploaded_file = st.file_uploader("Upload your sales CSV", type=["csv"])

if uploaded_file:
    # Load data
    sales = pd.read_csv(uploaded_file, parse_dates=['Date'])
    st.subheader("Raw Data")
    st.dataframe(sales.head())

    # Aggregation
    daily = aggregate_sales(sales)
    st.subheader("Aggregated Daily Sales")
    st.dataframe(daily.head())

    # Rolling average parameter
    rolling_window = st.sidebar.slider("Rolling Average Window", min_value=2, max_value=52, value=8)
    plot_time_series(daily['Weekly_Sales'], f'Total Sales Over Time ({rolling_window}-period rolling)', rolling_window)

    # Seasonal Decomposition
    period = int(365 / ((daily.index[1] - daily.index[0]).days))
    st.subheader("Seasonal Decomposition")
    decompose_series(daily['Weekly_Sales'], period)

    # ADF Test
    st.subheader("ADF Test (Stationarity)")
    adf_test(daily['Weekly_Sales'])

    # Sidebar SARIMA parameters
    st.sidebar.subheader("SARIMA Parameters")
    p = st.sidebar.number_input("p", min_value=0, max_value=5, value=1)
    d = st.sidebar.number_input("d", min_value=0, max_value=2, value=1)
    q = st.sidebar.number_input("q", min_value=0, max_value=5, value=1)
    P = st.sidebar.number_input("P", min_value=0, max_value=5, value=1)
    D = st.sidebar.number_input("D", min_value=0, max_value=2, value=1)
    Q = st.sidebar.number_input("Q", min_value=0, max_value=5, value=1)
    m = st.sidebar.number_input("Seasonal Period (m)", min_value=1, max_value=60, value=52)

    # SARIMA Forecast
    st.subheader("SARIMA Forecast")
    forecast_sarima, conf_sarima = fit_sarima(daily['Weekly_Sales'], order=(p, d, q), seasonal_order=(P, D, Q, m))
    plot_forecast(daily['Weekly_Sales'], forecast_sarima, conf_sarima, 'SARIMA Forecast vs Actual')

    # Prophet parameters
    st.sidebar.subheader("Prophet Settings")
    yearly_seasonality = st.sidebar.checkbox("Yearly Seasonality", value=True)
    weekly_seasonality = st.sidebar.checkbox("Weekly Seasonality", value=True)
    daily_seasonality = st.sidebar.checkbox("Daily Seasonality", value=False)

    # Prophet Forecast
    st.subheader("Prophet Forecast")
    model_prophet, forecast_prophet = fit_prophet(
        daily,
        steps=30
    )
    model_prophet.plot(forecast_prophet)
    st.pyplot()

    # Download forecast results
    csv_download = forecast_prophet[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv(index=False)
    st.download_button(
        label="Download Prophet Forecast as CSV",
        data=csv_download,
        file_name='prophet_forecast.csv',
        mime='text/csv'
    )

else:
    st.info("Please upload a CSV file with 'Date' and 'Weekly_Sales' columns to begin.")
