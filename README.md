## Internship

This project was built during the remote [data science internship](https://www.skill-me-intern.in/internships/data-science?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe data science internship](https://img.shields.io/static/v1?label=SkillMe&message=data%20science%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=2704)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=2704

# FinanceForecaster — Stock Trend & Next-Day Forecast Dashboard

An interactive Streamlit dashboard built across Weeks 1–4 of the SkillMe Data Science internship to explore `AAPL`, `MSFT`, and `TSLA` price histories, moving-average crossover signals, and honest next-day closing price evaluations.

> **Disclaimer:** Not financial advice — for educational and learning purposes only.

## Project Structure

- `app.py`: Streamlit dashboard with `@st.cache_data(ttl=3600)` live market fetching (with local CSV fallback), date-range filtering, crossover metrics, model forecast comparison, and a `$1,000` backtest expander.
- `models/`: Saved per-ticker scikit-learn `Pipeline` artifacts (`*_lr_pipeline.joblib`) and `metrics_manifest.joblib` from the chronological 80/20 evaluation.
- `data/`: Optional engineered CSV exports (`<TICKER>_features.csv`).

## Setup & Run

```bash
git clone <your-repo-url>
cd financeforecaster
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

