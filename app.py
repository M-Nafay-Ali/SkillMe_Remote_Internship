from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# Page Config & Paths
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FinanceForecaster | Trend & Forecast Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
TICKERS = ["AAPL", "MSFT", "TSLA"]
FEATURES = ["ma_20", "ma_50", "return_1d", "lag_1"]

# -----------------------------------------------------------------------------
# Custom Dark Fintech Styling (Bold Highlighted Headings + High-Contrast Cards)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(circle at 15% 18%, rgba(56, 189, 248, 0.22), transparent 42%),
            radial-gradient(circle at 85% 12%, rgba(16, 185, 129, 0.16), transparent 38%),
            linear-gradient(135deg, #060a13 0%, #0d1526 55%, #111827 100%);
        color: #f8fafc;
    }

    .main .block-container {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 16px;
        padding: 1.8rem 2.2rem;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        max-width: 1240px;
    }

    [data-testid="stHeading"] h1,
    .main h1 {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-size: 2.3rem !important;
        font-weight: 900 !important;
        letter-spacing: -0.02em;
        padding: 0.55rem 1.05rem !important;
        border-radius: 12px !important;
        background: linear-gradient(90deg, rgba(2, 132, 199, 0.94), rgba(79, 70, 229, 0.88), rgba(5, 150, 105, 0.82)) !important;
        border: 1px solid rgba(125, 211, 252, 0.60) !important;
        box-shadow: 0 10px 28px rgba(14, 165, 233, 0.28) !important;
        margin-bottom: 0.55rem !important;
    }

    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3,
    .main h2,
    .main h3 {
        color: #f0f9ff !important;
        -webkit-text-fill-color: #f0f9ff !important;
        font-weight: 800 !important;
        letter-spacing: 0.01em;
        padding: 0.55rem 1rem !important;
        border-left: 6px solid #38bdf8 !important;
        border-top: 1px solid rgba(56, 189, 248, 0.38) !important;
        border-right: 1px solid rgba(56, 189, 248, 0.18) !important;
        border-bottom: 1px solid rgba(56, 189, 248, 0.18) !important;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.32), rgba(30, 41, 59, 0.82) 65%, rgba(15, 23, 42, 0.45)) !important;
        border-radius: 0 10px 10px 0 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.20) !important;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.96), rgba(15, 23, 42, 0.94));
        border: 1px solid rgba(56, 189, 248, 0.42);
        border-radius: 12px;
        padding: 14px 16px;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }

    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #7dd3fc;
        box-shadow: 0 10px 24px rgba(56, 189, 248, 0.28);
    }

    div[data-testid="stMetric"] label,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] span {
        color: #7dd3fc !important;
        -webkit-text-fill-color: #7dd3fc !important;
        opacity: 1 !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        font-weight: 800 !important;
    }

    label[data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #e2e8f0 !important;
        -webkit-text-fill-color: #e2e8f0 !important;
        opacity: 1 !important;
    }

    /* Explicit high-contrast styling for form submit & regular buttons */
    div[data-testid="stFormSubmitButton"] > button,
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
        background: linear-gradient(90deg, #0284c7, #2563eb) !important;
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        border: 1px solid #7dd3fc !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.25rem !important;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.35) !important;
    }

    div[data-testid="stFormSubmitButton"] > button:hover,
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
        background: linear-gradient(90deg, #0ea5e9, #3b82f6) !important;
        border-color: #bae6fd !important;
    }

    div[data-testid="stExpander"] {
        background: rgba(30, 41, 59, 0.84);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 12px;
    }

    div[data-testid="stExpander"] summary p {
        color: #f0f9ff !important;
        font-weight: 700 !important;
    }

    .disclaimer-box {
        background: rgba(14, 116, 144, 0.30);
        border: 1px solid rgba(56, 189, 248, 0.38);
        border-left: 5px solid #38bdf8;
        border-radius: 10px;
        padding: 0.8rem 1.1rem;
        color: #f1f5f9;
        margin: 0.6rem 0 1.2rem 0;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers: Features, Data Loading, Safe Model Loading
# -----------------------------------------------------------------------------
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().sort_index()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out[["Close"]].dropna() if "Close" in out.columns else out
    out.index = pd.to_datetime(out.index)
    out["ma_20"] = out["Close"].rolling(window=20).mean()
    out["ma_50"] = out["Close"].rolling(window=50).mean()
    out["return_1d"] = out["Close"].pct_change()
    out["lag_1"] = out["Close"].shift(1)

    out["above"] = (out["ma_20"] > out["ma_50"]).astype(int)
    out["signal"] = out["above"].diff().fillna(0)
    return out


def _load_local_csv(ticker: str) -> pd.DataFrame:
    csv_path = DATA_DIR / f"{ticker}_features.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df_csv = pd.read_csv(csv_path, index_col=0, parse_dates=True).sort_index()
    return compute_features(df_csv)


def _download_yf(ticker: str) -> pd.DataFrame:
    raw = yf.download(
        ticker,
        period="2y",
        interval="1d",
        progress=False,
        auto_adjust=True,
        threads=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()
    return compute_features(raw)


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_data(ticker: str, allow_live_yf: bool = False):
    ticker = ticker.strip().upper()
    local_df = _load_local_csv(ticker)

    if allow_live_yf:
        try:
            live_df = _download_yf(ticker)
            if not live_df.empty:
                return live_df, "Live yfinance (cached 1h)"
        except Exception:
            pass

    if not local_df.empty:
        return local_df, f"Local snapshot ({ticker}_features.csv)"

    try:
        live_df = _download_yf(ticker)
        if not live_df.empty:
            return live_df, "Live yfinance (cached 1h)"
    except Exception:
        pass

    return pd.DataFrame(), "Unavailable"


@st.cache_resource(show_spinner=False)
def load_model_and_manifest(ticker: str, fallback_df: pd.DataFrame | None = None):
    ticker = ticker.strip().upper()
    model_path = MODELS_DIR / f"{ticker}_lr_pipeline.joblib"
    manifest_path = MODELS_DIR / "metrics_manifest.joblib"

    manifest = {}
    if manifest_path.exists():
        try:
            manifest = joblib.load(manifest_path)
        except Exception:
            manifest = {}

    ticker_metrics = manifest.get(ticker) if isinstance(manifest, dict) else None

    pipe = None
    if model_path.exists():
        try:
            pipe = joblib.load(model_path)
        except Exception:
            pipe = None

    if pipe is None:
        work = _load_local_csv(ticker)
        if work.empty and fallback_df is not None and not fallback_df.empty:
            work = compute_features(fallback_df)

        if not work.empty and "Close" in work.columns:
            work["next_close"] = work["Close"].shift(-1)
            train_df = work.dropna(subset=FEATURES + ["next_close"])
            split_idx = int(len(train_df) * 0.8)
            if split_idx > 10:
                prep = ColumnTransformer(
                    [("num", StandardScaler(), FEATURES)], remainder="drop"
                )
                pipe = Pipeline([("prep", prep), ("model", LinearRegression())])
                pipe.fit(
                    train_df[FEATURES].iloc[:split_idx],
                    train_df["next_close"].iloc[:split_idx],
                )

    return pipe, ticker_metrics


def style_plotly(fig: go.Figure, title: str = "", y_title: str = "Price (USD)") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#e0f2fe")),
        template="plotly_dark",
        paper_bgcolor="rgba(15, 23, 42, 0.65)",
        plot_bgcolor="rgba(15, 23, 42, 0.40)",
        hovermode="x unified",
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(
            title="Date",
            rangeslider=dict(visible=True, thickness=0.05),
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.14)",
        ),
        yaxis=dict(
            title=y_title,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.14)",
        ),
    )
    return fig


def run_backtest(df_view: pd.DataFrame, initial_capital: float = 1000.0) -> pd.DataFrame:
    bt = df_view[["Close", "ma_20", "ma_50"]].dropna().copy()
    bt["ret"] = bt["Close"].pct_change().fillna(0.0)
    bt["position"] = (bt["ma_20"] > bt["ma_50"]).astype(int).shift(1).fillna(0)
    bt["strategy_ret"] = bt["position"] * bt["ret"]
    bt["buy_hold"] = initial_capital * (1.0 + bt["ret"]).cumprod()
    bt["crossover"] = initial_capital * (1.0 + bt["strategy_ret"]).cumprod()
    return bt


# -----------------------------------------------------------------------------
# Header & Controls
# -----------------------------------------------------------------------------
st.title("📈 FinanceForecaster Dashboard")
st.markdown(
    "Interactive OHLCV trend explorer, moving-average crossover diagnostics, and honest next-day closing price evaluation."
)
st.markdown(
    '<div class="disclaimer-box">'
    "<strong>Not financial advice — for educational purposes only.</strong> "
    "Short-term stock prices are noisy; always benchmark regression forecasts against a naive persistence baseline."
    "</div>",
    unsafe_allow_html=True,
)

ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.0, 1.1, 2.0, 0.9])
with ctrl1:
    preset_ticker = st.selectbox("Select Ticker", TICKERS, index=0)
with ctrl2:
    custom_ticker = st.text_input(
        "Or Type Any Ticker",
        value="",
        placeholder="e.g. NVDA, GOOGL",
    ).strip().upper()
ticker = custom_ticker if custom_ticker else preset_ticker

with ctrl4:
    st.write("")
    st.write("")
    allow_live_yf = st.toggle(
        "Try live yfinance",
        value=True,
        help="Pulls live 2y daily bars from Yahoo Finance (cached 1h).",
    )

df_full, data_source = load_stock_data(ticker, allow_live_yf=allow_live_yf)
if df_full.empty:
    st.error(f"Could not load data for {ticker} from local CSV or yfinance.")
    st.stop()

min_date = df_full.index.min().date()
max_date = df_full.index.max().date()
with ctrl3:
    date_range = st.slider(
        "Date Range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
        format="YYYY-MM-DD",
    )

df = df_full.loc[str(date_range[0]) : str(date_range[1])].copy()
if df.empty:
    df = df_full.copy()

st.caption(f"Data source: **{data_source}** · Active ticker: **{ticker}** · Rows in view: **{len(df)}**")

# -----------------------------------------------------------------------------
# Top KPI Cards
# -----------------------------------------------------------------------------
latest_close = float(df["Close"].iloc[-1])
bull_count = int((df["signal"] == 1).sum())
bear_count = int((df["signal"] == -1).sum())

crossovers = df[df["signal"] != 0]
if not crossovers.empty:
    last_sig_val = int(crossovers["signal"].iloc[-1])
    last_sig_label = "Bullish (+1)" if last_sig_val == 1 else "Bearish (-1)"
    last_sig_date = crossovers.index[-1].strftime("%Y-%m-%d")
else:
    last_sig_label = "Neutral (0)"
    last_sig_date = "N/A"

k1, k2, k3, k4 = st.columns(4)
k1.metric("Latest Close", f"${latest_close:,.2f}")
k2.metric("Bullish Crossovers", f"{bull_count}")
k3.metric("Bearish Crossovers", f"{bear_count}")
with k4:
    st.metric("Most Recent Signal", last_sig_label)
    st.caption(f"Signal date: {last_sig_date}")

# -----------------------------------------------------------------------------
# Main Interactive Price & Crossover Chart
# -----------------------------------------------------------------------------
st.subheader(f"{ticker} Closing Price, Moving Averages & Crossovers")

fig_price = go.Figure()
fig_price.add_trace(
    go.Scatter(x=df.index, y=df["Close"], name="Close", line=dict(color="#38bdf8", width=2.2))
)
fig_price.add_trace(
    go.Scatter(x=df.index, y=df["ma_20"], name="MA 20", line=dict(color="#a78bfa", width=1.6, dash="dot"))
)
fig_price.add_trace(
    go.Scatter(x=df.index, y=df["ma_50"], name="MA 50", line=dict(color="#f87171", width=1.6))
)

bull_pts = df[df["signal"] == 1]
bear_pts = df[df["signal"] == -1]
if not bull_pts.empty:
    fig_price.add_trace(
        go.Scatter(
            x=bull_pts.index,
            y=bull_pts["Close"],
            mode="markers",
            name="Bullish Cross (+1)",
            marker=dict(symbol="triangle-up", size=11, color="#34d399", line=dict(width=1, color="#064e3b")),
        )
    )
if not bear_pts.empty:
    fig_price.add_trace(
        go.Scatter(
            x=bear_pts.index,
            y=bear_pts["Close"],
            mode="markers",
            name="Bearish Cross (-1)",
            marker=dict(symbol="triangle-down", size=11, color="#fb7185", line=dict(width=1, color="#4c0519")),
        )
    )

fig_price = style_plotly(fig_price, title=f"{ticker} Trend & MA Crossover Signals", y_title="Price (USD)")
st.plotly_chart(fig_price, width="stretch")

# -----------------------------------------------------------------------------
# Next-Day Close Forecast vs. Naive Baseline
# -----------------------------------------------------------------------------
st.subheader("Next-Day Close Forecast vs. Naive Baseline")

pipe, ticker_metrics = load_model_and_manifest(ticker, fallback_df=df_full)

eval_df = df_full.copy()
eval_df["next_close"] = eval_df["Close"].shift(-1)
eval_df = eval_df.dropna(subset=FEATURES + ["next_close"])
split_idx = int(len(eval_df) * 0.8)

valid_rows = df_full.dropna(subset=FEATURES)
if pipe is not None and not eval_df.empty and not valid_rows.empty:
    latest_features = valid_rows.iloc[-1]
    latest_row = valid_rows.iloc[[-1]][FEATURES]
    lr_next_close = float(pipe.predict(latest_row)[0])

    test_df = eval_df.iloc[split_idx:]
    y_test = test_df["next_close"].values
    naive_pred = test_df["Close"].values
    lr_pred = pipe.predict(test_df[FEATURES])

    live_lr_mae = mean_absolute_error(y_test, lr_pred)
    live_lr_rmse = float(np.sqrt(mean_squared_error(y_test, lr_pred)))
    live_naive_mae = mean_absolute_error(y_test, naive_pred)
    live_naive_rmse = float(np.sqrt(mean_squared_error(y_test, naive_pred)))
    live_lr_r2 = r2_score(y_test, lr_pred)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Naive Baseline (Today's Close)", f"${latest_close:,.2f}")
    m2.metric("Linear Regression Next Close", f"${lr_next_close:,.2f}")
    m3.metric(
        "Test MAE (LR vs. Naive)",
        f"{live_lr_mae:.4f}",
        delta=f"{live_lr_mae - live_naive_mae:+.4f} vs naive",
        delta_color="inverse",
    )
    m4.metric(
        "Test RMSE (LR vs. Naive)",
        f"{live_lr_rmse:.4f}",
        delta=f"{live_lr_rmse - live_naive_rmse:+.4f} vs naive",
        delta_color="inverse",
    )

    if isinstance(ticker_metrics, dict):
        st.caption(
            f"Chronological 80/20 manifest — "
            f"Naive MAE: {ticker_metrics.get('naive_mae', live_naive_mae):.4f}, "
            f"Naive RMSE: {ticker_metrics.get('naive_rmse', live_naive_rmse):.4f}, "
            f"LR R²: {ticker_metrics.get('lr_r2', live_lr_r2):.4f}"
        )
    else:
        st.caption(
            f"Live 80/20 split — Naive MAE: {live_naive_mae:.4f}, "
            f"Naive RMSE: {live_naive_rmse:.4f}, LR R²: {live_lr_r2:.4f}"
        )

    fig_eval = go.Figure()
    fig_eval.add_trace(
        go.Scatter(x=test_df.index, y=y_test, name="Actual Next Close", line=dict(color="#f8fafc", width=2))
    )
    fig_eval.add_trace(
        go.Scatter(x=test_df.index, y=lr_pred, name="Linear Regression", line=dict(color="#38bdf8", width=1.8, dash="dash"))
    )
    fig_eval.add_trace(
        go.Scatter(x=test_df.index, y=naive_pred, name="Naive Persistence", line=dict(color="#fbbf24", width=1.5, dash="dot"))
    )
    fig_eval = style_plotly(fig_eval, title=f"{ticker} Test Set: Actual vs. LR vs. Naive", y_title="Price (USD)")
    st.plotly_chart(fig_eval, width="stretch")

    # -------------------------------------------------------------------------
    # Interactive What-If Forecast Tester
    # -------------------------------------------------------------------------
    st.subheader("Interactive What-If Forecast Tester")
    st.caption("Edit the feature values below (pre-filled with the latest bar) and click Predict to inspect the model output.")

    with st.form(f"tester_form_{ticker}"):
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            in_lag_1 = st.number_input("lag_1 / Current Close ($)", value=float(latest_features["lag_1"]), step=0.5, format="%.2f")
        with t2:
            in_ma_20 = st.number_input("ma_20 ($)", value=float(latest_features["ma_20"]), step=0.5, format="%.2f")
        with t3:
            in_ma_50 = st.number_input("ma_50 ($)", value=float(latest_features["ma_50"]), step=0.5, format="%.2f")
        with t4:
            in_ret_1d = st.number_input("return_1d (%)", value=float(latest_features["return_1d"] * 100.0), step=0.25, format="%.2f")

        submitted = st.form_submit_button("Predict Next Close")

    if submitted:
        custom_X = pd.DataFrame(
            [{
                "ma_20": in_ma_20,
                "ma_50": in_ma_50,
                "return_1d": in_ret_1d / 100.0,
                "lag_1": in_lag_1,
            }]
        )[FEATURES]
        pred_val = float(pipe.predict(custom_X)[0])
        delta_usd = pred_val - in_lag_1
        delta_pct = (delta_usd / in_lag_1 * 100.0) if in_lag_1 != 0 else 0.0
        regime = "Bullish (MA20 > MA50)" if in_ma_20 > in_ma_50 else "Bearish (MA20 <= MA50)"

        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Next Close", f"${pred_val:,.2f}")
        r2.metric("Implied Move vs. lag_1", f"{delta_usd:+,.2f}", delta=f"{delta_pct:+.2f}%")
        r3.metric("Trend Regime", regime)
else:
    st.warning("Forecast pipeline is unavailable for this ticker. Check `models/` or `data/`.")

# -----------------------------------------------------------------------------
# Stretch Goal: $1,000 Crossover Backtest vs. Buy & Hold
# -----------------------------------------------------------------------------
with st.expander("Stretch Goal: $1,000 Crossover Backtest vs. Buy & Hold", expanded=False):
    bt = run_backtest(df, initial_capital=1000.0)
    if not bt.empty:
        final_bh = float(bt["buy_hold"].iloc[-1])
        final_co = float(bt["crossover"].iloc[-1])

        b1, b2, b3 = st.columns(3)
        b1.metric("Buy & Hold Final Value", f"${final_bh:,.2f}", delta=f"{((final_bh / 1000) - 1) * 100:+.2f}%")
        b2.metric("MA Crossover Final Value", f"${final_co:,.2f}", delta=f"{((final_co / 1000) - 1) * 100:+.2f}%")
        b3.metric("Spread (Crossover - B&H)", f"${final_co - final_bh:+,.2f}")

        fig_bt = go.Figure()
        fig_bt.add_trace(
            go.Scatter(x=bt.index, y=bt["buy_hold"], name="Buy & Hold ($1,000)", line=dict(color="#34d399", width=2.2))
        )
        fig_bt.add_trace(
            go.Scatter(x=bt.index, y=bt["crossover"], name="MA 20/50 Crossover ($1,000)", line=dict(color="#a78bfa", width=2.2))
        )
        fig_bt = style_plotly(fig_bt, title=f"{ticker} Equity Curve ($1,000 Initial)", y_title="Portfolio Value (USD)")
        st.plotly_chart(fig_bt, width="stretch")

        st.download_button(
            label=f"Download {ticker} Backtest CSV",
            data=bt.to_csv().encode("utf-8"),
            file_name=f"{ticker}_backtest.csv",
            mime="text/csv",
        )
    else:
        st.info("Not enough data in the selected date range to run the backtest.")
