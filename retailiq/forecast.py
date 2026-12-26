"""Baselines, global regression models and recursive multi-step forecasts."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .features import FEATURES, NUMERIC, LOOKBACK, next_day_features, training_features

MODELS = ["Naive", "Moving Average", "Linear Regression", "LightGBM", "XGBoost"]


def safe_category_name(feature, category):
    # LightGBM rejects punctuation in feature names. IDs remain unchanged in data.
    digest = hashlib.sha256(str(category).encode()).hexdigest()[:20]
    return f"{feature}_{digest}"


def fit_model(name, history, seed=42):
    if name in MODELS[:2]:
        return None
    if name == "Linear Regression":
        estimator = LinearRegression()
        number_transform = StandardScaler()
    elif name == "LightGBM":
        from lightgbm import LGBMRegressor
        estimator = LGBMRegressor(n_estimators=180, learning_rate=0.05, num_leaves=24,
                                  random_state=seed, n_jobs=2, verbosity=-1)
        number_transform = "passthrough"
    elif name == "XGBoost":
        from xgboost import XGBRegressor
        estimator = XGBRegressor(n_estimators=180, learning_rate=0.05, max_depth=5,
                                 subsample=0.9, colsample_bytree=0.9,
                                 random_state=seed, n_jobs=2, tree_method="hist",
                                 objective="reg:squarederror")
        number_transform = "passthrough"
    else:
        raise ValueError(f"Unknown model {name}")
    data = training_features(history)
    if data.empty:
        raise ValueError("Not enough history for lag features.")
    # Fit category encoding and scaling only on the training window.
    # Pandas output gives estimators consistent feature names.
    preprocessor = ColumnTransformer([
        ("num", number_transform, NUMERIC),
        ("id", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="first", feature_name_combiner=safe_category_name), ["series"]),
    ]).set_output(transform="pandas")
    pipeline = make_pipeline(preprocessor, estimator)
    pipeline.fit(data[FEATURES], data.sales)
    return pipeline


def forecast(name, model, history, horizon=28):
    """At each future date, append predictions, never held-out actuals."""
    if horizon < 1:
        raise ValueError("horizon must be positive.")
    history = history.sort_values(["series", "date"])
    groups = list(history.groupby("series", sort=True))
    ids = [key for key, _ in groups]
    histories = [g.sales.to_list() for _, g in groups]
    if min(map(len, histories)) < LOOKBACK:
        raise ValueError("At least 28 days of history are required.")
    static = pd.DataFrame([{"series": key, "store_id": g.store_id.iloc[0],
                            "item_id": g.item_id.iloc[0]} for key, g in groups])
    origin = history.date.max()
    result = []
    for step in range(1, horizon+1):
        date = origin + pd.Timedelta(days=step)
        if name == "Naive":
            values = np.array([h[-1] for h in histories])
        elif name == "Moving Average":
            values = np.array([np.mean(h[-7:]) for h in histories])
        elif name in MODELS[2:]:
            values = model.predict(next_day_features(ids, histories, date))
        else:
            raise ValueError(f"Unknown model {name}")
        values = np.maximum(0, values)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite forecast.")
        for h, value in zip(histories, values):
            h.append(float(value))
        result.append(static.assign(date=date, prediction=values, horizon_day=step, model=name))
    return pd.concat(result, ignore_index=True)
