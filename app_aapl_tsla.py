# =========================================================
# 📊 Stock Price Trend Predictor (AAPL + TSLA LSTM Model)
# ✨ Improved UI + Color Theme + TensorFlow Fix
# =========================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error

# ---------------------------------------------
# 🔧 FIX: TensorFlow Session Bug
# ---------------------------------------------
tf.keras.backend.clear_session()

# ---------------------------------------------
# 🖼️ PAGE CONFIGURATION + CUSTOM STYLING
# ---------------------------------------------
st.set_page_config(page_title="📈 Stock Trend Predictor", layout="wide")

# 🌈 Custom CSS Styling
st.markdown("""
    <style>
    body {
        background: linear-gradient(180deg, #0a0a23 0%, #1e1e2f 100%);
        color: #f5f5f5;
        font-family: 'Poppins', sans-serif;
    }
    .stApp {
        background: linear-gradient(180deg, #0a0a23 0%, #1e1e2f 100%);
    }
    h1, h2, h3 {
        color: #00c8ff !important;
        font-weight: 700 !important;
    }
    .stMetric label {
        color: #00ffcc !important;
    }
    .stSidebar {
        background: #101020;
    }
    .css-1q8dd3e, .css-10trblm {
        color: #ffffff !important;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🚀 Stock Price Trend Predictor using LSTM")
st.caption("📘 Model trained on Apple (AAPL) & Tesla (TSLA) for 10 years (2015–2024)")

# ---------------------------------------------
# 🧭 SIDEBAR INPUT CONTROLS
# ---------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.text_input("Enter Stock Symbol (e.g., AAPL, TSLA, MSFT):", "AAPL")
    start_date = st.date_input("Start Date", pd.to_datetime("2015-01-01"))
    end_date = st.date_input("End Date", pd.to_datetime("2024-12-31"))
    st.markdown("---")
    st.info("Uses past 60 days to predict the next day's closing price.")

# ---------------------------------------------
# 📥 FETCH DATA
# ---------------------------------------------
st.subheader("📊 Fetching Stock Data")
st.write(f"Downloading **{ticker}** data from {start_date} to {end_date} ...")

data = yf.download(ticker, start=start_date, end=end_date)
if data.empty:
    st.error("❌ No data found. Try another stock or date range.")
    st.stop()

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data.reset_index(inplace=True)
data = data.dropna()

# Compute features
data["MA7"] = data["Close"].rolling(7).mean()
data["MA14"] = data["Close"].rolling(14).mean()
data["Pct_Change"] = data["Close"].pct_change()
data = data.dropna().reset_index(drop=True)

st.success(f"✅ Data Loaded Successfully! Total Records: {len(data)}")

# ---------------------------------------------
# 📈 HISTORICAL VISUALIZATION
# ---------------------------------------------
st.subheader("📉 Historical Price Trend")
st.line_chart(data[["Date", "Close"]].set_index("Date"))

# ---------------------------------------------
# 🧠 LOAD MODEL + SCALERS
# ---------------------------------------------
MODEL_PATH = "models/stock_lstm_aapl_tsla_final.keras"
FEAT_SCALER_PATH = "models/feat_scaler.save"
TARGET_SCALER_PATH = "models/target_scaler.save"

try:
    model = load_model(MODEL_PATH)
    feat_scaler = joblib.load(FEAT_SCALER_PATH)
    target_scaler = joblib.load(TARGET_SCALER_PATH)
    st.success("✅ Model & Scalers Loaded Successfully!")
except:
    model = load_model("stock_lstm_aapl_tsla_final.keras")
    feat_scaler = joblib.load("feat_scaler.save")
    target_scaler = joblib.load("target_scaler.save")
    st.warning("⚠️ Loaded from root directory (for local test).")

# ---------------------------------------------
# 🧮 FEATURE PREPARATION
# ---------------------------------------------
FEATURES = ["Close", "Open", "High", "Low", "Volume", "MA7", "MA14", "Pct_Change"]
for col in FEATURES:
    if col not in data.columns:
        data[col] = 0.0

X_all = data[FEATURES].values.astype(float)
X_scaled = feat_scaler.transform(X_all)

# Create sequences
time_step = 60
if len(X_scaled) <= time_step:
    st.warning("⚠️ Not enough data (need at least 60 days). Try larger range.")
    st.stop()

X_seq = np.array([X_scaled[i-time_step:i] for i in range(time_step, len(X_scaled))])
y_real = data["Close"].values[time_step:]

# ---------------------------------------------
# 🔮 MODEL PREDICTION
# ---------------------------------------------
pred_scaled = model.predict(X_seq, verbose=0)
pred_prices = target_scaler.inverse_transform(pred_scaled).flatten()

# Metrics
mse = mean_squared_error(y_real, pred_prices)
rmse = np.sqrt(mse)

col1, col2 = st.columns(2)
col1.metric("📘 Mean Squared Error", f"{mse:.3f}")
col2.metric("📗 Root Mean Squared Error", f"{rmse:.3f}")

# ---------------------------------------------
# 🕐 NEXT-DAY FORECAST
# ---------------------------------------------
X_input = X_scaled[-time_step:].reshape(1, time_step, len(FEATURES))
pred_next_scaled = model.predict(X_input)
pred_next = target_scaler.inverse_transform(pred_next_scaled)[0][0]
last_close = data["Close"].iloc[-1]

change_pct = (pred_next - last_close) / last_close * 100

st.markdown("### 🔮 Next-Day Price Forecast")
col1, col2, col3 = st.columns(3)
col1.metric("Last Close", f"${last_close:.2f}")
col2.metric("Predicted Next Close", f"${pred_next:.2f}")

if change_pct > 0.3:
    col3.success(f"📈 UPTREND (+{change_pct:.2f}%)")
elif change_pct < -0.3:
    col3.error(f"📉 DOWNTREND ({change_pct:.2f}%)")
else:
    col3.info(f"⚖️ STABLE ({change_pct:.2f}%)")

# ---------------------------------------------
# 📊 VISUAL 1 — Actual vs Predicted
# ---------------------------------------------
st.subheader("📊 Actual vs Predicted Prices")
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(y_real[-200:], label="Actual", color="#00e6e6")
ax.plot(pred_prices[-200:], label="Predicted", linestyle="--", color="#ffcc00")
ax.set_facecolor("#101020")
ax.legend()
st.pyplot(fig)

# ---------------------------------------------
# 📅 VISUAL 2 — Last 60 Days + Forecast
# ---------------------------------------------
st.subheader("📆 Last 60 Days & Next-Day Forecast")
fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(data["Date"].iloc[-60:], data["Close"].iloc[-60:], color="#00c8ff", label="Last 60 Days")
ax2.scatter(data["Date"].iloc[-1] + pd.Timedelta(days=1), pred_next, color="#ff3366", s=90, label="Next Prediction")
ax2.set_facecolor("#101020")
ax2.legend()
plt.xticks(rotation=45)
st.pyplot(fig2)

# ---------------------------------------------
# FOOTER
# ---------------------------------------------
st.markdown("---")
st.caption("💡 Developed by Team **Market Forecasters** | Model: LSTM | Stocks: AAPL & TSLA | Theme: Neon Dark Mode")

