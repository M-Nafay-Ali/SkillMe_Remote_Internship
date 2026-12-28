from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="FinanceForecaster | Trend & Forecast Studio",
    page_icon="📈",
    layout="wide",
)

# Subtle dark-glass card styling for KPIs and disclaimer banner
st.markdown(
    """
    <style>
    .disclaimer-box {
        background: linear-gradient(120deg, rgba(16, 42, 67, 0.92), rgba(24, 64, 92, 0.88));
        border-left: 4px solid #f59e0b;
        padding: 0.85rem 1.1rem;
        border-radius: 0.5rem;
        color: #f8fafc;
        margin-bottom: 1rem;
    }
    .stMetric {
        background-color: rgba(15, 23, 42, 0.04);
        padding: 0.65rem 0.8rem;
        border-radius: 0.5rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

TICKERS = ["AAPL", "MSFT", "TSLA"]
FEATURES = ["ma_20", "ma_50", "return_1d", "lag_1"]
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"


def compute_features(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy().sort_index()
    close = df["Close"].astype(float)

    df["return_1d"] = close.pct_change()
    df["ma_20"] = close.rolling(20, min_periods=20).mean()
    df["ma_50"] = close.rolling(50, min_periods=50).mean()
    df["lag_1"] = close.shift(1)

    prev_20 = df["ma_20"].shift(1)
    prev_50 = df["ma_50"].shift(1)

    bull = (prev_20 <= prev_50) & (df["ma_20"] > df["ma_50"])
    bear = (prev_20 >= prev_50) & (df["ma_20"] < df["ma_50"])

    df["signal"] = 0
    df.loc[bull, "signal"] = 1
    df.loc[bear, "signal"] = -1

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    df["rsi_14"] = rsi.where(~(avg_gain.isna() | avg_loss.isna()), np.nan)

    return df


@st.cache_data(ttl=3600, show_spinner="Fetching market data...")
def load_ticker_data(ticker: str, period: str = "2y") -> tuple[pd.DataFrame, str]:
    try:
        raw = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        if raw is not None and not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw.index = pd.to_datetime(raw.index)
            return compute_features(raw), "Live yfinance (cached 1h)"
    except Exception:
        pass

    csv_path = DATA_DIR / f"{ticker}_features.csv"
    if csv_path.exists():
        cached = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        if "signal" not in cached.columns:
            cached = compute_features(cached)
        return cached.sort_index(), "Local CSV fallback"

    return pd.DataFrame(), "Unavailable"


@st.cache_resource
def load_model_and_manifest(ticker: str):
    model_path = MODELS_DIR / f"{ticker}_lr_pipeline.joblib"
    manifest_path = MODELS_DIR / "metrics_manifest.joblib"
    pipe = joblib.load(model_path) if model_path.exists() else None
    manifest = joblib.load(manifest_path) if manifest_path.exists() else {}
    return pipe, manifest.get(ticker)


# Header & prominent disclaimer
st.title("📈 FinanceForecaster Dashboard")
st.caption(
    "Interactive OHLCV trend explorer, MA crossover diagnostics, and honest next-day closing price evaluation."
)
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Not financial advice — for educational purposes only.</strong>
        Short-term stock prices are noisy; always benchmark regression forecasts against a naive persistence baseline.
    </div>
    """,
    unsafe_allow_html=True,
)

# Controls
col_ctrl1, col_ctrl2 = st.columns([1, 2])
with col_ctrl1:
    ticker = st.selectbox("Select Ticker", TICKERS, index=0)

df, source_label = load_ticker_data(ticker, period="2y")
if df.empty:
    st.error(f"Could not load data for {ticker}. Check internet access or data/{ticker}_features.csv.")
    st.stop()

min_date = df.index.min().date()
max_date = df.index.max().date()

with col_ctrl2:
    start_date, end_date = st.slider(
        "Date Range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
    )

view_df = df.loc[str(start_date):str(end_date)].copy()
st.caption(f"Data source: **{source_label}** · Rows in view: **{len(view_df)}**")

# Summary metrics: crossover counts + most recent signal
bull_count = int((view_df["signal"] == 1).sum())
bear_count = int((view_df["signal"] == -1).sum())
nonzero_signals = view_df.loc[view_df["signal"] != 0, "signal"]
if not nonzero_signals.empty:
    last_val = int(nonzero_signals.iloc[-1])
    last_date = nonzero_signals.index[-1].strftime("%Y-%m-%d")
    recent_label = f"{'Bullish (+1)' if last_val == 1 else 'Bearish (-1)'} ({last_date})"
else:
    recent_label = "None"

m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest Close", f"${view_df['Close'].iloc[-1]:.2f}")
m2.metric("Bullish Crossovers", bull_count)
m3.metric("Bearish Crossovers", bear_count)
m4.metric("Most Recent Signal", recent_label)

# Price + Moving Averages + Crossover markers
fig = go.Figure()
fig.add_trace(go.Scatter(x=view_df.index, y=view_df["Close"], name="Close", mode="lines"))
fig.add_trace(go.Scatter(x=view_df.index, y=view_df["ma_20"], name="MA 20", mode="lines"))
fig.add_trace(go.Scatter(x=view_df.index, y=view_df["ma_50"], name="MA 50", mode="lines"))

bull_pts = view_df[view_df["signal"] == 1]
bear_pts = view_df[view_df["signal"] == -1]
fig.add_trace(
    go.Scatter(
        x=bull_pts.index,
        y=bull_pts["Close"],
        name="Bullish Cross (+1)",
        mode="markers",
        marker=dict(symbol="triangle-up", size=11, color="green"),
    )
)
fig.add_trace(
    go.Scatter(
        x=bear_pts.index,
        y=bear_pts["Close"],
        name="Bearish Cross (-1)",
        mode="markers",
        marker=dict(symbol="triangle-down", size=11, color="red"),
    )
)
fig.update_layout(
    title=f"{ticker} Closing Price, Moving Averages & Crossovers",
    xaxis_title="Date",
    yaxis_title="Price (USD)",
    hovermode="x unified",
    height=440,
)
st.plotly_chart(fig, use_container_width=True)

# Forecast section
st.subheader("Next-Day Close Forecast vs. Naive Baseline")
pipe, ticker_metrics = load_model_and_manifest(ticker)
latest_features = df[FEATURES].dropna().tail(1)

naive_next = float(df["Close"].iloc[-1])
if pipe is not None and not latest_features.empty:
    lr_next = float(pipe.predict(latest_features)[0])
else:
    lr_next = np.nan

f1, f2, f3, f4 = st.columns(4)
f1.metric("Naive Baseline (Today's Close)", f"${naive_next:.2f}")
f2.metric("Linear Regression Next Close", "N/A" if np.isnan(lr_next) else f"${lr_next:.2f}")

if ticker_metrics:
    f3.metric(
        "Test MAE (LR vs. Naive)",
        f"{ticker_metrics['lr_mae']:.4f}",
        delta=f"{ticker_metrics['naive_mae'] - ticker_metrics['lr_mae']:+.4f} vs naive",
    )
    f4.metric(
        "Test RMSE (LR vs. Naive)",
        f"{ticker_metrics['lr_rmse']:.4f}",
        delta=f"{ticker_metrics['naive_rmse'] - ticker_metrics['lr_rmse']:+.4f} vs naive",
    )
    st.caption(
        f"Chronological 80/20 manifest — Naive MAE: {ticker_metrics['naive_mae']:.4f}, "
        f"Naive RMSE: {ticker_metrics['naive_rmse']:.4f}, LR R²: {ticker_metrics['lr_r2']:.4f}"
    )
else:
    st.warning(f"Missing `models/{ticker}_lr_pipeline.joblib`. Run the export cell from Week 3/4 first.")

# Stretch goal: $1,000 crossover strategy vs. buy-and-hold
with st.expander("Stretch Goal: $1,000 Crossover Backtest vs. Buy & Hold"):
    bt = view_df.copy()
    bt["ret"] = bt["Close"].pct_change().fillna(0.0)

    # State machine: 1 (invested) on bullish cross, 0 (cash) on bearish cross
    pos = np.zeros(len(bt), dtype=float)
    state = 0.0
    for i, sig in enumerate(bt["signal"].to_numpy()):
        if sig == 1:
            state = 1.0
        elif sig == -1:
            state = 0.0
        pos[i] = state

    # Shift position by 1 day to avoid same-bar lookahead
    bt["strategy_ret"] = pd.Series(pos, index=bt.index).shift(1).fillna(0.0) * bt["ret"]
    bt["buy_hold_1000"] = 1000.0 * (1.0 + bt["ret"]).cumprod()
    bt["crossover_1000"] = 1000.0 * (1.0 + bt["strategy_ret"]).cumprod()

    b1, b2 = st.columns(2)
    b1.metric("Buy & Hold ($1,000)", f"${bt['buy_hold_1000'].iloc[-1]:.2f}")
    b2.metric("Crossover Signal ($1,000)", f"${bt['crossover_1000'].iloc[-1]:.2f}")

    bt_fig = go.Figure()
    bt_fig.add_trace(go.Scatter(x=bt.index, y=bt["buy_hold_1000"], name="Buy & Hold ($1,000)"))
    bt_fig.add_trace(go.Scatter(x=bt.index, y=bt["crossover_1000"], name="Crossover Signal ($1,000)"))
    bt_fig.update_layout(xaxis_title="Date", yaxis_title="Portfolio Value (USD)", height=340)
    st.plotly_chart(bt_fig, use_container_width=True)
