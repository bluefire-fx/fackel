from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

### Reading the Data ###

data_path = Path("electricity-load-forecasting/continuous dataset.csv")

data = pd.read_csv(data_path)

print(data.shape)
print(data.sample(5))
print(data.dtypes)

### Configuration ###

dt_col = "datetime"
y_col = "nat_demand"

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (14, 5)

### Preprocess the Data ###

def preprocess_data(
    data: pd.DataFrame,
    dt_col="datetime",
    truncate_covid_period=True
) -> pd.DataFrame:

    data[dt_col] = pd.to_datetime(data[dt_col])
    data = data.sort_values(dt_col).set_index(dt_col)

    if truncate_covid_period:
        cutoff_date = pd.Timestamp("2020-01-07") # First Tuesday of 2020 we see a clear decline in the electricity load in the covid period this is an outlier period

        data = data[data.index < cutoff_date]

    return data


data_preprocessed = preprocess_data(data)

### EDA ###

y = data_preprocessed[y_col].copy()

y_filled = y.interpolate(limit=24, limit_direction="both")  # fill up to 24 steps gaps


print(data.shape)
print("Start:", data.index.min(), " End:", data.index.max())
print("Missing y:", data[y_col].isna().mean())
print("Duplicate timestamps:", data.index.duplicated().sum())

# If duplicate timestamps exist, aggregate (mean is common; you can also sum)
if data.index.duplicated().any():
    data = data.groupby(level=0)[y_col].mean().to_frame()


# 1) Raw time series + rolling mean/std
#
#  What we see
#     1. The level slowly increases over the years (your rolling mean creeps upward).
#     2. The rolling std is fairly stable, but the mean is not flat.
#     3. There are a few big downward dips (not typical demand behavior -> likely missing data/outages/data glitches).
#
#
# 2) Distribution plot (histogram)
#
#   What we see
#
#     The load distribution looks not perfectly bell-shaped (it’s a bit “lumpy”).
#
#   Why that happens
#
#     Electricity demand is often a mixture of regimes:
#     nights vs daytime,
#     weekdays vs weekends,
#     winter vs summer. So we get multiple “clusters” of values.


fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)

y.plot(ax=axes[0], color="tab:blue", linewidth=1)
axes[0].set_title("Load over time (raw)")

sns.histplot(y.dropna(), bins=80, kde=True, ax=axes[1], color="tab:green")
axes[1].set_title("Distribution of load")

roll = y.rolling(24*7)  # 7 days if hourly; adjust if your freq differs
axes[2].plot(y.index, y, alpha=0.35, label="filled", color="tab:blue")
axes[2].plot(roll.mean(), label="Rolling mean (7d)", color="black")
axes[2].plot(roll.std(), label="Rolling std (7d)", color="tab:red")
axes[2].set_title("Rolling mean/std (check non-stationarity)")
axes[2].legend()

plt.tight_layout()
plt.savefig("eda/timeseries_and_rolling_mean.png")

# 3) Hour / Day-of-week / Month seasonality plots + heatmap
#
# What we see (very strong signals)
#
#     Hour-of-day boxplot: clear daily cycle (low overnight, high daytime).
#     DOW boxplot: weekends differ from weekdays (typical).
#     Month boxplot: there is a monthly/seasonal shift (weather/season effects).

tmp = y.to_frame("load").copy()
tmp["hour"] = tmp.index.hour
tmp["dow"] = tmp.index.day_of_week  # Mon=0
tmp["month"] = tmp.index.month

fig, axes = plt.subplots(1, 3, figsize=(18, 4))

sns.boxplot(data=tmp, x="hour", y="load", ax=axes[0], color="lightsteelblue")
axes[0].set_title("Hourly seasonality (boxplot)")
axes[0].tick_params(axis="x", labelrotation=90)

sns.boxplot(data=tmp, x="dow", y="load", ax=axes[1], color="thistle")
axes[1].set_title("Day-of-week seasonality (0=Mon)")

sns.boxplot(data=tmp, x="month", y="load", ax=axes[2], color="palegreen")
axes[2].set_title("Monthly seasonality")

plt.tight_layout()
plt.savefig("eda/boxplots_plot.png")


pivot = tmp.pivot_table(values="load", index="dow", columns="hour", aggfunc="mean")
plt.figure(figsize=(14, 4))
sns.heatmap(pivot, cmap="viridis")
plt.title("Mean load by day-of-week × hour")
plt.xlabel("Hour")
plt.ylabel("DOW (0=Mon)")
plt.savefig("eda/heatmap.png")


# 4) Decomposition (period = 168)

# Decomposed using 168, which is 24 hours x 7 days = weekly seasonality (hourly data)
#
# What we see:
#
#     1. Trend: slowly rising.
#     2. Seasonal: stable weekly repeating pattern.
#     3. Residuals: mostly noise + some big negative events (outliers).

period = 24*7  # weekly seasonality if hourly

decomp = seasonal_decompose(y_filled.dropna(), model="additive", period=period)
decomp.plot()
plt.suptitle(f"Seasonal decomposition (period={period})", y=0.98)
plt.tight_layout()
plt.savefig("eda/decomposition.png")

# 5) ACF / PACF
#
# What we see
#
#     1. The ACF shows repeated structure (strong correlation at repeating lags).
#     2. For load, we typically see big ACF spikes around 24, 48, 72, ... (daily) and also around 168 (weekly).

series = y_filled.dropna()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(series, lags=200, ax=axes[0])
plot_pacf(series, lags=200, ax=axes[1], method="ywm")
axes[0].set_title("ACF")
axes[1].set_title("PACF")
plt.tight_layout()
plt.savefig("eda/acf_pacf.png")

# 6) Spike detection on first differences
#
# Flagged 13 spikes in the change from one step to the next.
#
# What that means
#
#     These are time points where the load jumps up/down far more than usual.
#
# They can:
#
#     1. distort stationarity tests,
#     2. hurt training,
#     3. cause big forecast errors if not handled.
#
# Takeaway: At minimum, mark these points and look at them.
#           We don’t always delete them-sometimes we clip/winsorize,
#           sometimes we treat them as missing and interpolate,
#           sometimes you keep them but use robust models/losses.

dx = series.diff()
z = np.abs(stats.zscore(dx.dropna()))
spike_idx = dx.dropna().index[z > 5]  # threshold adjustable

print("Spike count (|z|>5 on diff):", len(spike_idx))

plt.figure(figsize=(14,4))
dx.plot(linewidth=1)
plt.scatter(spike_idx, dx.loc[spike_idx], color="red", s=12, label="flagged spikes")
plt.title("First difference with flagged spikes")
plt.legend()
plt.savefig("eda/spikes.png")
