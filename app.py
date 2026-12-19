from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Monthly Sales Forecasting", page_icon="📈", layout="wide")
st.title("📈 Monthly Sales Forecasting")
st.write("A simple student project to study past sales and estimate future monthly sales.")
st.info("The included CSV is illustrative/sample data created for this project. Replace it with real business data before using forecasts for decisions.")

@st.cache_data
def load_sample():
    file_path = Path(__file__).parent / "monthly_sales.csv"
    return pd.read_csv(file_path)

uploaded = st.sidebar.file_uploader("Upload your own CSV (Date and Sales columns)", type=["csv"])
if uploaded is not None:
    raw = pd.read_csv(uploaded)
else:
    raw = load_sample()

st.sidebar.header("Project settings")
horizon = st.sidebar.slider("Months to forecast", 1, 24, 12)
st.sidebar.caption("The sample file contains 5 years of monthly data.")

# Basic cleaning
if not {"Date", "Sales"}.issubset(raw.columns):
    st.error("CSV must contain columns named Date and Sales.")
    st.stop()

data = raw[["Date", "Sales"]].copy()
data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
data["Sales"] = pd.to_numeric(data["Sales"], errors="coerce")
data = data.dropna().sort_values("Date")
data = data.drop_duplicates(subset="Date", keep="last")
data = data.set_index("Date").resample("MS").sum()
data["Sales"] = data["Sales"].replace(0, np.nan).interpolate(method="time").ffill().bfill()
series = data["Sales"].astype(float)

if len(series) < 24:
    st.error("Please provide at least 24 months of monthly sales data.")
    st.stop()

st.subheader("1. Dataset")
c1, c2, c3 = st.columns(3)
c1.metric("Months of data", len(series))
c2.metric("Average monthly sales", f"{series.mean():,.0f}")
c3.metric("Latest sales", f"{series.iloc[-1]:,.0f}")
st.dataframe(data.tail(12), use_container_width=True)

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(series.index, series.values, marker="o", linewidth=1.5)
ax.set_title("Monthly sales over time")
ax.set_ylabel("Sales (units)")
ax.grid(alpha=.25)
st.pyplot(fig)

st.subheader("2. Trend and seasonality")
if len(series) >= 24:
    try:
        decomposition = seasonal_decompose(series, model="additive", period=12)
        fig2 = decomposition.plot()
        fig2.set_size_inches(10, 7)
        st.pyplot(fig2)
        st.caption("The chart separates the data into trend, seasonal and residual parts.")
    except Exception as e:
        st.warning("Decomposition could not be displayed for this dataset.")

st.subheader("3. Stationarity check")
try:
    adf_result = adfuller(series.dropna())
    st.write(f"ADF test p-value: **{adf_result[1]:.4f}**")
    if adf_result[1] < 0.05:
        st.write("The test gives evidence against a unit root (p-value below 0.05).")
    else:
        st.write("The test does not give strong evidence against a unit root (p-value 0.05 or above).")
except Exception:
    st.write("ADF test could not be calculated.")

st.subheader("4. Model training and testing")
# Chronological 70/15/15 split; no random shuffling
n = len(series)
train_end = int(n * 0.70)
val_end = int(n * 0.85)
train = series.iloc[:train_end]
validation = series.iloc[train_end:val_end]
test = series.iloc[val_end:]

def seasonal_naive(history, steps):
    vals = list(history.values)
    out = []
    for i in range(steps):
        out.append(vals[-12])
        vals.append(vals[-12])
    return np.array(out, dtype=float)

def moving_average(history, steps, window=3):
    vals = list(history.values)
    out = []
    for _ in range(steps):
        pred = float(np.mean(vals[-window:]))
        out.append(pred)
        vals.append(pred)
    return np.array(out)

def hw_forecast(history, steps):
    model = ExponentialSmoothing(history, trend="add", seasonal="add",
                                 seasonal_periods=12,
                                 initialization_method="estimated")
    fitted = model.fit(optimized=True)
    return np.asarray(fitted.forecast(steps), dtype=float)

def get_forecast(name, history, steps):
    if name == "Seasonal Naive":
        return seasonal_naive(history, steps)
    if name == "Moving Average":
        return moving_average(history, steps)
    return hw_forecast(history, steps)

if len(validation) >= 1 and len(test) >= 1:
    model_names = ["Seasonal Naive", "Moving Average", "Holt-Winters"]
    scores = []
    for name in model_names:
        try:
            pred = get_forecast(name, train, len(validation))
            scores.append({"Model": name, "Validation MAE": mean_absolute_error(validation, pred)})
        except Exception:
            scores.append({"Model": name, "Validation MAE": np.inf})
    score_df = pd.DataFrame(scores).sort_values("Validation MAE")
    valid_scores = score_df[np.isfinite(score_df["Validation MAE"])]
    if valid_scores.empty:
        st.error("Models could not be fitted. Please check the sales data.")
        st.stop()
    best_model = valid_scores.iloc[0]["Model"]
    st.write("Validation results (lower MAE is better):")
    st.dataframe(score_df.replace([np.inf], np.nan), use_container_width=True)
    st.write(f"Selected model: **{best_model}**")

    # Refit selected model using train + validation, then evaluate on untouched test
    history_for_test = series.iloc[:val_end]
    test_pred = get_forecast(best_model, history_for_test, len(test))
    mae = mean_absolute_error(test, test_pred)
    rmse = np.sqrt(mean_squared_error(test, test_pred))
    nonzero = np.where(np.asarray(test) != 0)[0]
    mape = np.mean(np.abs((np.asarray(test)[nonzero] - test_pred[nonzero]) / np.asarray(test)[nonzero])) * 100 if len(nonzero) else np.nan

    a, b, c = st.columns(3)
    a.metric("Test MAE", f"{mae:,.1f}")
    b.metric("Test RMSE", f"{rmse:,.1f}")
    c.metric("Test MAPE", f"{mape:.1f}%" if np.isfinite(mape) else "N/A")
    compare = pd.DataFrame({"Actual": test.values, "Forecast": test_pred}, index=test.index)
    st.dataframe(compare.round(1), use_container_width=True)
    fig3, ax3 = plt.subplots(figsize=(10, 3.5))
    ax3.plot(train.index, train.values, label="Training")
    ax3.plot(validation.index, validation.values, label="Validation")
    ax3.plot(test.index, test.values, marker="o", label="Actual test")
    ax3.plot(test.index, test_pred, marker="o", label="Predicted test")
    ax3.set_title("Test set: actual vs predicted")
    ax3.legend()
    ax3.grid(alpha=.25)
    st.pyplot(fig3)

    st.subheader("5. Future sales forecast")
    final_forecast = get_forecast(best_model, series, horizon)
    future_dates = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    forecast_df = pd.DataFrame({"Date": future_dates, "Forecast Sales": np.maximum(0, final_forecast).round(0).astype(int)})
    st.dataframe(forecast_df, use_container_width=True)
    fig4, ax4 = plt.subplots(figsize=(10, 3.5))
    ax4.plot(series.index, series.values, label="Past sales")
    ax4.plot(future_dates, forecast_df["Forecast Sales"], marker="o", label="Forecast")
    ax4.set_title("Future monthly sales forecast")
    ax4.legend()
    ax4.grid(alpha=.25)
    st.pyplot(fig4)
    st.download_button("Download forecast CSV", forecast_df.to_csv(index=False), "sales_forecast.csv", "text/csv")
else:
    st.warning("There are not enough observations for the train-validation-test split.")

st.subheader("6. Simple conclusion")
st.write("This project uses historical monthly sales to find a basic pattern and forecast upcoming months. The result is only an estimate. Actual sales can change because of price, marketing, festivals, competition and other factors.")
st.caption("Student project demonstration | Forecasts are not guaranteed to be accurate.")
