# Prophet Forecast Studio

Prophet Forecast Studio is a hosted Streamlit application that lets users upload arbitrary CSV datasets and automatically generates accurate time-series forecasts. An automated preprocessing pipeline cleans the data on import — parsing dates flexibly, averaging duplicate timestamps, interpolating missing numeric values, filling gaps in the date grid, and coercing non-numeric cells — so the underlying Prophet model produces reliable output even with messy or incomplete data. Features include configurable seasonality, growth modes, country holidays, external regressors, cross-validation, hyperparameter tuning, and CSV/JSON export of forecasts, metrics, and model configuration.

Independent Streamlit implementation of the requested StreamProphet workflow. Use Python 3.11 and run from this directory.

    python -m venv .venv

Activate the environment (Windows PowerShell: .venv\Scripts\Activate.ps1, Linux/macOS: source .venv/bin/activate), then run:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Open the local address printed by Streamlit. For hosting, deploy this folder on a Python server or Streamlit Community Cloud with app.py as the entry point. External regressors require known future values with a ds column. Select seasonalities that the history can resolve. The plotted uncertainty band is Prophet's default 80% interval. Tuning ranks candidates; set the winning values in Parameters to use them for a forecast.
