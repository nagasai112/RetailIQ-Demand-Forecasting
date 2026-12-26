"""Input adapters and a reproducible synthetic demo (not real retail data)."""
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["store_id", "item_id"]
COLUMNS = ["date", *KEYS, "sales"]


def validate(df):
    """Require balanced daily series; never silently fill missing observations."""
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    df = df[COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise").dt.normalize()
    if df.empty or df.isna().any().any():
        raise ValueError("Input is empty or contains missing values.")
    for key in KEYS:
        df[key] = df[key].astype(str)
    df["sales"] = pd.to_numeric(df["sales"], errors="raise").astype(float)
    if not np.isfinite(df.sales).all() or (df.sales < 0).any():
        raise ValueError("Sales must be finite, nonnegative numbers.")
    if df.duplicated(KEYS + ["date"]).any():
        raise ValueError("Duplicate store/item/date rows.")
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    dates = df.groupby(KEYS)["date"].agg(["min", "max", "size"])
    expected = (df.date.max() - df.date.min()).days + 1
    if not (dates["min"].eq(df.date.min()) & dates["max"].eq(df.date.max())
            & dates["size"].eq(expected)).all():
        raise ValueError("Each store/item must have one observation per day on the same calendar.")
    # JSON-like length prefix avoids collisions if IDs contain delimiters.
    df["series"] = df.store_id.str.len().astype(str) + ":" + df.store_id + df.item_id
    return df


def demo_data(days=420, seed=42):
    """24 synthetic daily demand series with weekly seasonality and a mild trend."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=days)
    t = np.arange(days)
    rows = []
    for s in range(3):
        for p in range(8):
            level = 15 + 3 * p + 4 * s
            weekend = np.where(dates.dayofweek >= 5, 1.28, 1.0)
            seasonal = 1 + 0.19 * np.sin(2 * np.pi * t / 365 + p / 3)
            rate = np.maximum(1, (level + 0.025 * t) * weekend * seasonal)
            sales = rng.poisson(rate)
            rows.append(pd.DataFrame({"date": dates, "store_id": f"Store {s+1}",
                                      "item_id": f"SKU-{p+1:02}", "sales": sales}))
    return validate(pd.concat(rows, ignore_index=True))


def load_csv(path):
    return validate(pd.read_csv(path, dtype={k: str for k in KEYS}))


def load_m5(folder, max_series=30, days=730, seed=42):
    """Load a reproducible M5 sample; do not melt the full 30k-series file."""
    folder = Path(folder)
    sales_path = folder / "sales_train_evaluation.csv"
    calendar_path = folder / "calendar.csv"
    if not sales_path.exists() or not calendar_path.exists():
        raise FileNotFoundError("Place sales_train_evaluation.csv and calendar.csv in the M5 folder.")
    if max_series < 1 or days < 1:
        raise ValueError("max_series and days must be positive.")
    if not {"d", "date"}.issubset(pd.read_csv(calendar_path, nrows=0).columns):
        raise ValueError("Use the original Kaggle M5 calendar.csv with d and date columns. No files were modified.")
    metadata = pd.read_csv(sales_path, usecols=KEYS, dtype=str)
    # Round-robin over shuffled rows in each store to spread the sample.
    rng = np.random.default_rng(seed)
    groups = [list(rng.permutation(g.index)) for _, g in metadata.groupby("store_id")]
    chosen = []
    while len(chosen) < min(max_series, len(metadata)):
        for group in groups:
            if group and len(chosen) < max_series:
                chosen.append(int(group.pop()))
    selected = set(chosen)
    header = pd.read_csv(sales_path, nrows=0).columns
    day_cols = sorted([c for c in header if c.startswith("d_")], key=lambda c: int(c[2:]))[-days:]
    wide = pd.read_csv(sales_path, usecols=KEYS + day_cols,
                       skiprows=lambda i: i != 0 and i-1 not in selected,
                       dtype={k: str for k in KEYS})
    calendar = pd.read_csv(calendar_path, usecols=["d", "date"])
    long = wide.melt(id_vars=KEYS, value_vars=day_cols, var_name="d", value_name="sales")
    long = long.merge(calendar, on="d", how="left", validate="many_to_one")
    return validate(long)
