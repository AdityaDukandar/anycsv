import hashlib
import io
import itertools
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from prophet.plot import plot_components_plotly, plot_plotly

st.set_page_config(page_title="Prophet Forecast Studio", layout="wide")
st.title("Prophet Forecast Studio")


def reset():
    st.cache_data.clear()
    st.cache_resource.clear()
    st.session_state.clear()


@st.cache_data(ttl=3600)
def sample():
    from urllib.request import urlopen
    try:
        with urlopen("https://raw.githubusercontent.com/facebook/prophet/main/examples/example_wp_log_peyton_manning.csv", timeout=5) as response:
            return pd.read_csv(response)
    except OSError:
        days = np.arange(365)
        return pd.DataFrame({"ds": pd.date_range("2025-01-01", periods=len(days)), "synthetic_daily_demand": 100 + days / 10 + 15 * np.sin(2*np.pi*days/7)})


def parse_dates(series):
    """Parse dates robustly; unparseable values become NaT."""
    return pd.to_datetime(series, format="mixed", utc=True, errors="coerce").dt.tz_localize(None)


def to_numeric(series):
    """Coerce a column to numeric; non-numeric values become NaN."""
    return pd.to_numeric(series, errors="coerce")


def _fill_numeric(frame, columns):
    """Interpolate then forward/backward fill missing numeric values in place."""
    for col in columns:
        frame[col] = frame[col].interpolate(limit_direction="both").ffill().bfill()


def prepare_dataframe(raw, date_col, target_col, regs):
    """Build a clean modeling frame resilient to missing values, duplicate
    timestamps, non-numeric cells, and irregular/missing dates.

    Returns a DataFrame with columns ``ds``, ``y`` and any selected regressors,
    sorted by ``ds`` with no missing timestamps or missing numeric values.
    """
    work = pd.DataFrame({
        "ds": parse_dates(raw[date_col]),
        "y": to_numeric(raw[target_col]),
    })
    for reg in regs:
        work[reg] = to_numeric(raw[reg])

    # Drop rows that carry no parseable timestamp.
    before = len(work)
    work = work.dropna(subset=["ds"]).copy()
    dropped = before - len(work)
    if dropped:
        st.warning(f"Dropped {dropped} row(s) with unparseable dates.")
    if work.empty:
        raise ValueError("No rows with valid timestamps remain after cleaning.")

    # Collapse duplicate timestamps by averaging all numeric columns.
    if work["ds"].duplicated().any():
        n_dup = int(work["ds"].duplicated().sum())
        work = work.groupby("ds", as_index=False).mean(numeric_only=True)
        st.info(f"Aggregated {n_dup} duplicate timestamp(s) by averaging values.")

    work = work.sort_values("ds").reset_index(drop=True)

    # Drop regressor columns that carry no numeric information at all.
    empty_regs = [c for c in regs if work[c].isna().all()]
    if empty_regs:
        work = work.drop(columns=empty_regs)
        st.warning(f"Dropped regressor(s) with no numeric data: {', '.join(empty_regs)}")
    regs = [c for c in regs if c in work.columns]

    numeric_cols = ["y"] + regs
    n_missing = int(work[numeric_cols].isna().sum().sum())
    if n_missing:
        _fill_numeric(work, numeric_cols)
        st.warning(f"Filled {n_missing} missing numeric value(s) by interpolation.")

    # A fully non-numeric target cannot be forecast; anything else is rescued.
    if work["y"].isna().all():
        raise ValueError("Target column has no parseable numeric values. Pick a different numeric column as the target.")
    # Final safety net: never leave a stray NaN in the target.
    work["y"] = work["y"].ffill().bfill().fillna(0.0)

    if len(work) < 2:
        raise ValueError("Need at least two valid observations after cleaning.")

    # Reindex onto a regular frequency grid so missing dates are filled.
    inferred = pd.infer_freq(work["ds"])
    if inferred and len(work) > 2:
        full = pd.date_range(work["ds"].iloc[0], work["ds"].iloc[-1], freq=inferred)
        before = len(work)
        work = work.set_index("ds").reindex(full).rename_axis("ds").reset_index()
        _fill_numeric(work, numeric_cols)
        added = len(work) - before
        if added:
            st.info(f"Filled {added} missing date(s) on the inferred {inferred} grid.")

    return work


def model_for(cfg):
    model = Prophet(**cfg["prophet"])
    if cfg["monthly"]:
        model.add_seasonality(name="monthly", period=30.4375, fourier_order=5)
    if cfg["country"]:
        model.add_country_holidays(country_name=cfg["country"])
    for reg in cfg["regressors"]:
        model.add_regressor(reg)
    return model


def main():
    st.button("Clear cache memory please", on_click=reset)
    st.header("1 · Data loading")
    with st.expander("Data format guide"):
        st.write("Upload any headered CSV up to 200 MB. One timestamp column and one numeric target are required; optional numeric regressors are supported. Dates are parsed flexibly and converted to UTC. Duplicate timestamps are averaged, missing numeric values are interpolated, and gaps in the date grid are filled, so results are produced regardless of missing values, redundancy, or schema variation.")
    upload = st.file_uploader("Historical data", type="csv")
    use_sample = st.checkbox("Download sample data from GitHub", disabled=upload is not None)
    if upload:
        raw = pd.read_csv(io.BytesIO(upload.getvalue()))
    elif use_sample:
        raw = sample()
        if "synthetic_daily_demand" in raw:
            st.info("GitHub is unavailable. Loaded the built-in synthetic daily demand example.")
    else:
        st.info("Choose a CSV or load the sample to begin.")
        return
    st.json(list(raw.columns))
    if len(raw.columns) < 2:
        raise ValueError("Include at least two columns.")
    dt = st.selectbox("Select date column", raw.columns)
    target = st.selectbox("Select values column", [c for c in raw if c != dt])
    regs = st.multiselect("Additional historical regressors",
                          [c for c in raw if c not in (dt, target)],
                          help="Optional numeric columns used as external regressors.")
    df = prepare_dataframe(raw, dt, target, regs)
    if st.checkbox("Chart data", value=True):
        preview = df.sort_values("ds")
        st.dataframe(preview, height=200)
        st.subheader("Dataframe description")
        st.dataframe(df[["y"]].describe())
        st.plotly_chart(px.line(preview, x="ds", y="y", title="Time series preview"))
    st.header("2 · Parameters")
    with st.expander("Horizon"):
        steps = st.number_input("Future periods", 1, 10000, 30)
        unit = st.selectbox("Forecast interval", ["Days", "Months", "Hours", "Weeks"])
    with st.expander("Seasonality and trend components"):
        mode = st.selectbox("Seasonality mode", ["additive", "multiplicative"])
        seasons = {s+"_seasonality": st.checkbox(s.title(), value=s=="weekly") for s in ("daily","weekly","yearly")}
        monthly = st.checkbox("Monthly")
    with st.expander("Growth model"):
        growth = st.selectbox("Growth", ["linear","logistic"])
        cap = None
        if growth == "logistic":
            cap = st.number_input("Capacity (floor is zero)", min_value=0.000001, value=max(1., float(df.y.max())*1.2))
            df["cap"] = cap
    with st.expander("Holidays"):
        country = st.selectbox("Country holiday calendar", [None,"IN","US","GB","DE","FR","CA","AU","BR","JP"], format_func=lambda v:v or "None")
    with st.expander("Hyperparameters"):
        cp = st.number_input("Changepoint prior scale", 0.001, 5., 0.05, format="%.3f")
        sp = st.number_input("Seasonality prior scale", 0.001, 100., 10., format="%.3f")
    with st.expander("External regressors"):
        extra = st.file_uploader("Future regressors CSV (ds and each selected column)", type="csv") if regs else None
    df = df.sort_values("ds").reset_index(drop=True)
    cfg = dict(prophet=dict(growth=growth,seasonality_mode=mode,changepoint_prior_scale=cp,seasonality_prior_scale=sp,**seasons),monthly=monthly,country=country,regressors=regs,cap=cap,steps=steps,unit=unit,date_column=dt,value_column=target)
    encoded = json.dumps(cfg,indent=2)
    key = hashlib.sha256(pd.util.hash_pandas_object(df,index=False).values.tobytes()+encoded.encode()).hexdigest()
    state = st.session_state
    if state.get("signature") != key:
        state.update(signature=key,model=None,forecast=None,metrics=None,tuning=None)
        for widget in ["fit","predict"]:
            state.pop(widget,None)
    last = df.ds.iloc[-1]
    offset = {"Days":pd.DateOffset(days=1),"Hours":pd.DateOffset(hours=1),"Weeks":pd.DateOffset(weeks=1),"Months":pd.offsets.MonthEnd() if last.is_month_end else pd.DateOffset(months=1)}[unit]
    future_dates = pd.DatetimeIndex([last+i*offset for i in range(1,steps+1)])
    st.header("3 · Forecast")
    fit = st.checkbox("Fit",key="fit")
    if fit:
        if state.model is None:
            with st.spinner("Fitting Prophet…"):
                state.model = model_for(cfg).fit(df)
        st.success(f"Model fitted successfully · Forecast ends {future_dates[-1]}")
    predict = st.checkbox("Predict",disabled=not fit,key="predict")
    if fit and predict:
        future = pd.DataFrame({"ds":future_dates})
        future_key = hashlib.sha256(extra.getvalue()).hexdigest() if extra else ""
        if regs:
            if extra is None:
                st.info("Upload known future regressor values for every forecast timestamp.")
            else:
                values = pd.read_csv(io.BytesIO(extra.getvalue()))
                values["ds"] = parse_dates(values["ds"])
                values = values.dropna(subset=["ds"]).drop_duplicates("ds", keep="first").set_index("ds")
                for reg in regs:
                    if reg not in values.columns:
                        values[reg] = np.nan
                    else:
                        values[reg] = to_numeric(values[reg])
                values = values.reindex(future_dates).rename_axis("ds").reset_index()
                present = [r for r in regs if r in values.columns]
                _fill_numeric(values, present)
                future = future.merge(values[["ds", *regs]], on="ds", how="left")
                future[regs] = future[regs].fillna(0.0)
        if not regs or extra:
            if cap is not None:
                future["cap"] = cap
            if state.forecast is None or state.get("future_key") != future_key:
                with st.spinner("Forecasting.."):
                    state.forecast = state.model.predict(pd.concat([df.drop(columns="y"),future],ignore_index=True))
                    state.future_key = future_key
            pred = state.forecast
            st.success("Prediction generated successfully")
            st.dataframe(pred)
            st.plotly_chart(plot_plotly(state.model,pred,changepoints=True))
            if st.checkbox("Show components"):
                st.plotly_chart(plot_components_plotly(state.model,pred))
    st.header("4 · Model validation")
    with st.expander("Explanation"):
        st.write("At each cutoff Prophet trains on earlier observations and predicts the next validation horizon. Comparing forecasts with later observations measures error on unseen dates. Historical regressor values used in validation should be available at prediction time.")
    with st.expander("Cross validation"):
        span = max(1,(last-df.ds.iloc[0]).days)
        initial = st.number_input("Initial training window (days)",1,value=max(1,span//2))
        spacing = st.number_input("Cutoff spacing (days)",1,value=max(1,span//8))
        horizon = st.number_input("Validation horizon (days)",1,value=max(1,span//8))
        cv = dict(initial=f"{initial} days",period=f"{spacing} days",horizon=f"{horizon} days")
        if state.get("cv_config") != cv:
            state.update(cv_config=cv,metrics=None,tuning=None)
        if st.button("Run cross-validation",disabled=not fit):
            state.metrics = performance_metrics(cross_validation(state.model,**cv))
    with st.expander("Metrics"):
        if state.metrics is not None:
            st.dataframe(state.metrics)
            metric = st.selectbox("Diagnostic plot",state.metrics.columns.drop("horizon"))
            display = state.metrics.assign(days=state.metrics.horizon.dt.total_seconds()/86400)
            st.plotly_chart(px.line(display,x="days",y=metric,markers=True))
        else:
            st.write("Run cross-validation to calculate error and interval coverage.")
        st.caption("Prophet may omit percentage errors when actual values are near zero.")
    st.header("5 · Hyperparameter tuning")
    st.markdown("[Prophet tuning documentation](https://meta.github.io/prophet/docs/diagnostics.html#hyperparameter-tuning)")
    objective = st.selectbox("Rank models by",["rmse","mape"])
    if st.button("Optimize Hyperparameters",disabled=not fit):
        scores = []
        grid = list(itertools.product(sorted({0.01,cp,0.5}),sorted({0.1,sp,10.})))
        bar = st.progress(0)
        for index,(c,s) in enumerate(grid,1):
            trial = dict(cfg,prophet=dict(cfg["prophet"],changepoint_prior_scale=c,seasonality_prior_scale=s))
            evaluated = cross_validation(model_for(trial).fit(df),**cv)
            score = performance_metrics(evaluated,rolling_window=1).iloc[0]
            scores.append(dict(changepoint_prior_scale=c,seasonality_prior_scale=s,rmse=score.rmse,mape=score.get("mape",np.nan)))
            bar.progress(index/len(grid))
        state.tuning = pd.DataFrame(scores)
    if state.tuning is not None:
        ranked = state.tuning.sort_values(objective)
        if ranked[objective].notna().any():
            st.write("Best configuration",ranked.iloc[0].to_dict())
        else:
            st.info("MAPE is unavailable for this series. Select RMSE to rank the models.")
        st.dataframe(ranked)
    st.header("6 · Export results")
    if fit and predict and state.forecast is not None and (not regs or extra):
        st.download_button("Export forecast (.csv)",state.forecast.to_csv(index=False),"forecast.csv","text/csv")
    if state.metrics is not None:
        st.download_button("Export model metrics (.csv)",state.metrics.to_csv(index=False),"metrics.csv","text/csv")
    st.download_button("Save model configuration (.json)",encoded,"configuration.json","application/json")
    st.button("Clear cache memory please",key="clear_bottom",on_click=reset)


try:
    main()
except (ValueError, KeyError, OSError, RuntimeError, OverflowError) as exc:
    st.error(str(exc))
