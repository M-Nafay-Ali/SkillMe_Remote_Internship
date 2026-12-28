# FinanceForecaster — Stock Trend & Next-Day Forecast Dashboard

[![SkillMe data science internship](https://img.shields.io/static/v1?label=SkillMe&message=data%20science%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=2704)
[![Streamlit](https://img.shields.io/badge/Streamlit-Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://finance-forecaster-76890.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

An interactive fintech-styled Streamlit dashboard built across Weeks 1–4 of the **SkillMe Remote Data Science Internship** to explore equity price histories, moving-average crossover signals, next-day closing price forecasts benchmarked against a naive persistence baseline, interactive what-if feature testing, and a `$1,000` strategy backtest.

> **Disclaimer:** Not financial advice — for educational and learning purposes only. Short-term stock returns are noisy; always benchmark regression models against naive baselines.

---

## Live Demo & Proof of Work

- **Live Streamlit App:** https://finance-forecaster-76890.streamlit.app
- **Verified Proof of Work (SkillMe Portfolio):** https://www.skill-me-intern.in/portfolio.html?student_id=2704
- **GitHub Repository:** https://github.com/M-Nafay-Ali/SkillMe_Remote_Internship

---

## Internship Milestone Context

This project was built during the remote [Data Science Internship](https://www.skill-me-intern.in/internships/data-science?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team, culminating in a deployed web application, reproducible evaluation artifacts, demo recording, and public write-up.

---

## Key Features

- **Preset & Custom Ticker Selection:** Switch between `AAPL`, `MSFT`, and `TSLA` or enter any custom ticker symbol (e.g., `NVDA`, `GOOGL`) with a toggleable `yfinance` live-fetch mode.
- **Rate-Limit-Safe Data Workflow:** Uses `@st.cache_data(ttl=3600)` caching for `yfinance` daily bars paired with local `data/<TICKER>_features.csv` snapshots to stay resilient against `HTTP 429` throttling.
- **Interactive Crossover & Trend Charts:** Dark-themed Plotly visualizations featuring `Close`, `MA 20`, `MA 50`, bullish/bearish crossover markers (`+1` / `-1`), unified hover tooltips, and range sliders.
- **Honest Forecasting Evaluation:** Chronological 80/20 holdout evaluation comparing a scikit-learn `LinearRegression` pipeline (`ma_20`, `ma_50`, `return_1d`, `lag_1`) against a naive persistence baseline using **MAE**, **RMSE**, and **R²**.
- **Safe Model Loader & Refit Fallback:** Loads saved `joblib` pipelines and falls back to refitting a `ColumnTransformer` + `StandardScaler` + `LinearRegression` pipeline from local CSV snapshots if unpickling/version mismatches occur.
- **Interactive What-If Forecast Tester:** Edit `lag_1`, `ma_20`, `ma_50`, and `return_1d` inside a form to inspect predicted next-day close, implied USD/% move, and trend regime.
- **Stretch Goal — $1,000 Crossover Backtest:** Compares a 1-day-lagged MA 20/50 crossover strategy against Buy & Hold with equity curves, spread metrics, and one-click CSV export.
- **High-Contrast Fintech UI:** Custom CSS dark styling with highlighted gradient headings, hover-glow KPI cards, and fixed button contrast.

---

## Project Structure

```text
.
├── app.py                          # Main Streamlit dashboard, CSS styling, safe loader, tester & backtest
├── requirements.txt                # Python dependencies for local and Streamlit Cloud deployment
├── data/
│   └── <TICKER>_features.csv       # Optional engineered OHLCV & feature snapshots (e.g., AAPL, MSFT, TSLA)
└── models/
    ├── <TICKER>_lr_pipeline.joblib # Saved per-ticker scikit-learn Pipeline artifacts
    └── metrics_manifest.joblib     # Chronological 80/20 evaluation metrics manifest

git clone [https://github.com/M-Nafay-Ali/SkillMe_Remote_Internship.git](https://github.com/M-Nafay-Ali/SkillMe_Remote_Internship.git)
cd SkillMe_Remote_Internship
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
## Key Analytical & Engineering Takeaways

- **Baselines prevent false confidence:** Next-day equity forecasting is noisy, so tracking `LinearRegression` MAE/RMSE/R² directly alongside naive persistence keeps model claims realistic.
- **Chronological splits avoid leakage:** Time-series evaluation preserves temporal order rather than shuffling rows.
- **Signal trade-offs show up in backtests:** Lagging moving-average crossovers can underperform Buy & Hold (and suffer whipsaws) during strong directional trends or sharp reversals.
- **Deployment resilience matters:** Combining local CSV fallbacks, caching, and defensive model loading keeps cloud apps usable under API rate limits or runtime constraints.

## Future Improvements

- Add walk-forward / rolling-window cross-validation.
- Incorporate transaction fees, bid-ask spreads, and slippage into the backtest engine.
- Benchmark regularized linear models (`Ridge`, `Lasso`) and gradient-boosted/tree models against the persistence baseline.

## 🛠️ Tech Stack

* **Frontend / Deployment:** Streamlit, Streamlit Cloud
* **Machine Learning / Deep Learning:** TensorFlow, Keras, Scikit-Learn
* **Model Interpretability:** Matplotlib,Seaborn,Plotly
* **Data Visualization:** Plotly Express, Plotly Graph Objects, Pandas, NumPy


## 📞 Contact Information:-
* **Email:-**[englandengland271@gmail.com]
* **Linkedin:-**[https://www.linkedin.com/in/mohammed-nafay-ali-16519138a?utm_source=share_via&utm_content=profile&utm_medium=member_android]
* **GitHub:-**[https://github.com/M-Nafay-Ali]
