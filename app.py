# =====================================================
# IMPORTS
# =====================================================
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

from textblob import TextBlob

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Cryptocurrency Time Series Analytics",
    layout="wide"
)

# =====================================================
# SIDEBAR CONTROLS
# =====================================================
st.sidebar.title("⚙️ Dashboard Controls")
symbol = st.sidebar.text_input("Cryptocurrency Symbol", "BTC-USD")
forecast_days = st.sidebar.slider("Forecast Horizon (Days)", 7, 60, 30)
run = st.sidebar.button("🚀 Run Analysis")

# =====================================================
# DATA LOADER
# =====================================================
def load_data(symbol):
    df = yf.download(symbol, period="2y")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.reset_index(inplace=True)
    return df

# =====================================================
# MAIN APPLICATION
# =====================================================
if run:
    df = load_data(symbol)

    if df.empty or len(df) < 150:
        st.error("❌ Not enough data available")
        st.stop()

    # =================================================
    # FEATURE ENGINEERING
    # =================================================
    df['Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Return'].rolling(20).std()
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()

    # RSI
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    rs = gain.rolling(14).mean() / loss.rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + rs))

    # =================================================
    # TITLE
    # =================================================
    st.title("📈 Cryptocurrency Time Series Analytics & Forecasting Dashboard")
    st.caption("Data • Indicators • Forecasting • Evaluation • Sentiment • Strategy")

    # =================================================
    # SECTION 1: EXECUTIVE KPIs
    # =================================================
    st.header("📊 Executive Market Summary")

    c1, c2, c3 = st.columns(3)
    c1.metric("Latest Closing Price", f"${df['Close'].iloc[-1]:.2f}")
    c2.metric("Latest Daily Return", f"{df['Return'].iloc[-1]:.2%}")
    c3.metric("Annualized Volatility", f"{df['Return'].std() * np.sqrt(252):.2%}")

    # =================================================
    # SECTION 2: PRICE CANDLESTICK
    # =================================================
    st.header("🕯️ Price Movement – Candlestick Chart")

    fig = go.Figure(go.Candlestick(
        x=df['Date'],
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close']
    ))
    fig.update_layout(template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 3: TREND ANALYSIS
    # =================================================
    st.header("📈 Trend Analysis – Moving Averages")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Close Price"))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_20'], name="SMA 20"))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['SMA_50'], name="SMA 50"))
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 4: VOLATILITY & RISK
    # =================================================
    st.header("⚠️ Market Risk – Volatility Analysis")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Volatility'], name="Rolling Volatility"))
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 5: FORECASTING MODELS
    # =================================================
    st.header("🔮 Time Series Forecasting Models")

    tab1, tab2, tab3 = st.tabs(["Prophet Model", "ARIMA Model", "LSTM Model"])

    # ---------------- PROPHET ----------------
    with tab1:
        st.subheader("🔮 Prophet Forecast – Trend & Seasonality")

        df_p = df[['Date', 'Close']].rename(columns={'Date':'ds','Close':'y'})
        df_p['ds'] = pd.to_datetime(df_p['ds']).dt.tz_localize(None)
        df_p.dropna(inplace=True)

        prophet_model = Prophet()
        prophet_model.fit(df_p)

        future = prophet_model.make_future_dataframe(periods=forecast_days)
        prophet_forecast = prophet_model.predict(future)

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_p['ds'], y=df_p['y'], name="Actual"))
        fig.add_trace(go.Scatter(x=prophet_forecast['ds'], y=prophet_forecast['yhat'], name="Forecast"))
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # ---------------- ARIMA ----------------
    with tab2:
        st.subheader("📉 ARIMA Forecast – Statistical Model")

        series = df['Close'].dropna()
        arima_model = ARIMA(series, order=(5,1,0))
        arima_fit = arima_model.fit()

        arima_forecast = arima_fit.forecast(steps=forecast_days)
        future_dates = pd.date_range(df['Date'].iloc[-1], periods=forecast_days+1, freq='D')[1:]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Actual"))
        fig.add_trace(go.Scatter(x=future_dates, y=arima_forecast, name="ARIMA Forecast"))
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # ---------------- LSTM ----------------
    with tab3:
        st.subheader("🧠 LSTM Forecast – Deep Learning Model")

        data = df['Close'].values.reshape(-1,1)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(data)

        X, y = [], []
        for i in range(60, len(scaled)):
            X.append(scaled[i-60:i, 0])
            y.append(scaled[i, 0])

        X, y = np.array(X), np.array(y)
        X = X.reshape(X.shape[0], X.shape[1], 1)

        lstm_model = Sequential([
            LSTM(50, return_sequences=True, input_shape=(60,1)),
            LSTM(50),
            Dense(1)
        ])
        lstm_model.compile(optimizer='adam', loss='mse')
        lstm_model.fit(X, y, epochs=5, batch_size=32, verbose=0)

        last_seq = scaled[-60:].reshape(1,60,1)
        lstm_preds = []

        for _ in range(forecast_days):
            pred = lstm_model.predict(last_seq, verbose=0)
            lstm_preds.append(pred[0,0])
            last_seq = np.concatenate((last_seq[:,1:,:], pred.reshape(1,1,1)), axis=1)

        lstm_preds = scaler.inverse_transform(
            np.array(lstm_preds).reshape(-1,1)
        ).flatten()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], name="Actual"))
        fig.add_trace(go.Scatter(x=future_dates, y=lstm_preds, name="LSTM Forecast"))
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 6: MODEL COMPARISON
    # =================================================
    st.header("📊 Forecast Model Comparison – MAE & RMSE")

    eval_days = min(30, forecast_days)
    actual = df['Close'].values[-eval_days:]

    metrics_df = pd.DataFrame({
        "Model": ["Prophet", "ARIMA", "LSTM"],
        "MAE": [
            mean_absolute_error(actual, prophet_forecast['yhat'].values[-eval_days:]),
            mean_absolute_error(actual, arima_fit.forecast(eval_days)),
            mean_absolute_error(actual, lstm_preds[:eval_days])
        ],
        "RMSE": [
            np.sqrt(mean_squared_error(actual, prophet_forecast['yhat'].values[-eval_days:])),
            np.sqrt(mean_squared_error(actual, arima_fit.forecast(eval_days))),
            np.sqrt(mean_squared_error(actual, lstm_preds[:eval_days]))
        ]
    })

    st.dataframe(metrics_df, use_container_width=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=metrics_df['Model'], y=metrics_df['MAE'], name="MAE"))
    fig.add_trace(go.Bar(x=metrics_df['Model'], y=metrics_df['RMSE'], name="RMSE"))
    fig.update_layout(template="plotly_dark", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 7: SENTIMENT ANALYSIS
    # =================================================
    st.header("📰 Market Sentiment Analysis")

    text = st.text_area("Paste Crypto News / Tweets")
    if text:
        polarity = TextBlob(text).sentiment.polarity
        st.metric("Sentiment Polarity Score", f"{polarity:.2f}")

    # =================================================
    # SECTION 8: STRATEGY BACKTEST
    # =================================================
    st.header("📉 Strategy Backtesting – SMA Strategy")

    df['Position'] = np.where(df['Close'] > df['SMA_20'], 1, 0)
    df['Strategy_Return'] = df['Position'].shift(1) * df['Return']
    df['Equity_Curve'] = (1 + df['Strategy_Return']).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['Equity_Curve'], name="Equity Curve"))
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

    # =================================================
    # SECTION 9: DATA EXPLORER
    # =================================================
    st.header("📁 Data Explorer & Export")

    st.dataframe(df, use_container_width=True)
    st.download_button(
        "⬇️ Download Dataset (CSV)",
        df.to_csv(index=False),
        file_name=f"{symbol}_dataset.csv"
    )

else:
    st.info("👈 Select options in the sidebar and click **Run Analysis**")
