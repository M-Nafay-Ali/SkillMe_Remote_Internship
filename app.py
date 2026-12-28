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
# Custom Dark Fintech Styling (Background + Highlighted Headings + Glass Cards)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background:
            linear-gradient(135deg, rgba(10, 15, 28, 0.88) 0%, rgba(15, 23, 42, 0.82) 100%),
            url("https://images.unsplash.com/photo-1611974789855-9c2a0a7236a3?auto=format&fit=crop&w=1920&q=80");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #f8fafc;
    }

    .main .block-container {
        background: rgba(15, 23, 42, 0.60);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 16px;
        padding: 1.8rem 2.2rem;
        margin-top: 1rem;
        margin-bottom: 1.5rem;
        max-width: 1200px;
    }

    h1 {
        background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
        margin-bottom: 0.2rem !important;
    }

    h2, h3 {
        color: #e0f2fe !important;
        border-left: 4px solid #38bdf8;
        padding: 0.28rem 0 0.28rem 0.75rem;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.20), transparent);
        border-radius: 4px;
        margin-top: 1.3rem !important;
    }

    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.80);
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 12px;
        padding: 14px 16px;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
    }

    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        border-color: #38bdf8;
        box-shadow: 0 8px 20px rgba(56, 189, 248, 0.24);
    }

    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-weight: 700;
    }

    div[data-testid="stMetricLabel"] {
        color: #cbd5e1 !important;
    }

    div[data-testid="stExpander"] {
        background: rgba(30, 41, 59, 0.70);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
    }

    .disclaimer-box {
        background: rgba(14, 116, 144, 0.22);
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #e2e8f0;
        margin: 0.6rem 0 1.1rem 0;
        font-size: 0.94rem;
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
    out["ma_20"] = out["Close"].rolling(window=20).mean()
    out["ma_50"] = out["Close"].rolling(window=50).mean()
    out["return_1d"] = out["Close"].pct_change()
    out["lag_1"] = out["Close"].shift(1)

    # Moving-average crossover signals (+1 bullish, -1 bearish)
    out["above"] = (out["ma_20"] > out["ma_50"]).astype(int)
    out["signal"] = out["above"].diff().fillna(0)
    
