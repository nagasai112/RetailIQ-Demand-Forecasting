"""All target-derived features use information strictly before the target date."""
import numpy as np
import pandas as pd

LAGS = (1, 7, 14, 28)
WINDOWS = (7, 28)
CALENDAR = ["dow_sin", "dow_cos", "month_sin", "month_cos", "weekend", "trend"]
NUMERIC = [f"lag_{n}" for n in LAGS] + [
    f"rolling_{stat}_{n}" for n in WINDOWS for stat in ("mean", "std")
] + CALENDAR
FEATURES = ["series"] + NUMERIC
LOOKBACK = max(*LAGS, *WINDOWS)


def calendar_features(dates):
    date = pd.to_datetime(dates)
    dow = date.dt.dayofweek
    month = date.dt.month - 1
    return pd.DataFrame({
        "dow_sin": np.sin(2*np.pi*dow/7), "dow_cos": np.cos(2*np.pi*dow/7),
        "month_sin": np.sin(2*np.pi*month/12), "month_cos": np.cos(2*np.pi*month/12),
        "weekend": (dow >= 5).astype(int),
        "trend": (date - pd.Timestamp("2000-01-01")).dt.days / 365.25,
    }, index=date.index)


def training_features(history):
    frame = history.sort_values(["series", "date"]).copy()
    group = frame.groupby("series", sort=False).sales
    for n in LAGS:
        frame[f"lag_{n}"] = group.shift(n)
    for n in WINDOWS:
        frame[f"rolling_mean_{n}"] = group.transform(lambda x: x.shift(1).rolling(n).mean())
        frame[f"rolling_std_{n}"] = group.transform(lambda x: x.shift(1).rolling(n).std(ddof=0))
    frame[CALENDAR] = calendar_features(frame.date)
    return frame.dropna(subset=NUMERIC)


def next_day_features(series_ids, histories, date):
    """Features identical to training, calculated from known/predicted history."""
    data = {"series": list(series_ids)}
    for n in LAGS:
        data[f"lag_{n}"] = [h[-n] for h in histories]
    for n in WINDOWS:
        data[f"rolling_mean_{n}"] = [np.mean(h[-n:]) for h in histories]
        data[f"rolling_std_{n}"] = [np.std(h[-n:], ddof=0) for h in histories]
    frame = pd.DataFrame(data)
    frame[CALENDAR] = calendar_features(pd.Series([date] * len(series_ids)))
    return frame[FEATURES]
