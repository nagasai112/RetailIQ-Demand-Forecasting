"""Chronological train/validation/test evaluation and final future forecast."""
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .features import NUMERIC, LOOKBACK, FEATURES, training_features
from .forecast import MODELS, fit_model, forecast
from .metrics import score, improvement

JOIN = ["date", "series", "store_id", "item_id"]


def split_history(df, horizon):
    end = df.date.max()
    test_start = end - pd.Timedelta(days=horizon-1)
    val_start = test_start - pd.Timedelta(days=horizon)
    train = df[df.date < val_start].copy()
    val = df[(df.date >= val_start) & (df.date < test_start)].copy()
    test = df[df.date >= test_start].copy()
    if train.date.nunique() < LOOKBACK + 30:
        raise ValueError(f"Need at least {LOOKBACK+30+2*horizon} consecutive daily observations per series.")
    return train, val, test


def evaluate(name, model, history, actual, horizon):
    pred = forecast(name, model, history, horizon)
    merged = pred.merge(actual[JOIN + ["sales"]], on=JOIN, how="inner", validate="one_to_one")
    if len(merged) != len(actual) or len(merged) != len(pred):
        raise ValueError("Prediction dates/series do not match actuals.")
    merged = merged.rename(columns={"sales": "actual"})
    return score(merged.actual, merged.prediction), merged


def run(df, output, source, horizon=28, models=None, seed=42):
    if not 1 <= horizon <= 90:
        raise ValueError("horizon must be in 1..90")
    models = list(MODELS if models is None else models)
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODELS) or "Naive" not in models:
        raise ValueError("Choose distinct supported models, including Naive for the benchmark.")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = split_history(df, horizon)
    pretest = pd.concat([train, val])
    metrics, predictions = [], []
    for name in models:
        started = time.perf_counter()
        print(f"Evaluating {name}...", flush=True)
        fitted = fit_model(name, train, seed)
        result, val_predictions = evaluate(name, fitted, train, val, horizon)
        metrics.append({"model": name, "split": "Validation", **result})
        predictions.append(val_predictions.assign(split="Validation"))
        fitted = fit_model(name, pretest, seed)
        result, test_predictions = evaluate(name, fitted, pretest, test, horizon)
        metrics.append({"model": name, "split": "Test", **result})
        predictions.append(test_predictions.assign(split="Test"))
        print(f"  Test RMSE: {result['RMSE']:.3f} ({time.perf_counter()-started:.1f}s)", flush=True)
    metrics = pd.DataFrame(metrics)
    winner = metrics[metrics.split == "Validation"].sort_values("RMSE").iloc[0].model
    test_scores = metrics[metrics.split == "Test"].set_index("model")
    baseline_rmse = float(test_scores.loc["Naive", "RMSE"])
    winner_rmse = float(test_scores.loc[winner, "RMSE"])
    final_model = fit_model(winner, df, seed)
    future = forecast(winner, final_model, df, horizon)
    # Group encoded identifiers separately from the engineered features.
    importance = pd.DataFrame(columns=["feature", "importance", "method"])
    if final_model is not None:
        prep, estimator = final_model.steps[0][1], final_model.steps[1][1]
        if hasattr(estimator, "feature_importances_"):
            names = prep.get_feature_names_out()
            values = estimator.feature_importances_
            importance = pd.DataFrame({"feature": [n.split("__",1)[1] if n.startswith("num__") else "series identity" for n in names],
                                       "importance": values, "method": "model-native importance"})
            importance = importance.groupby(["feature","method"], as_index=False).importance.sum().sort_values("importance", ascending=False)
    metadata = {
        "dataset": source, "is_synthetic": source == "Synthetic demo",
        "records": int(len(df)), "series": int(df.series.nunique()),
        "stores": int(df.store_id.nunique()), "products": int(df.item_id.nunique()),
        "history_start": str(df.date.min().date()), "history_end": str(df.date.max().date()),
        "train_end": str(train.date.max().date()), "validation_start": str(val.date.min().date()),
        "validation_end": str(val.date.max().date()), "test_start": str(test.date.min().date()),
        "test_end": str(test.date.max().date()),
        "models_compared": len(models), "models": models, "engineered_numeric_features": len(NUMERIC),
        "feature_names": NUMERIC, "training_rows_after_lags": len(training_features(train)),
        "horizon": horizon, "winner": winner, "test_rmse": winner_rmse,
        "naive_test_rmse": baseline_rmse,
        "rmse_reduction_vs_naive_pct": improvement(baseline_rmse, winner_rmse),
        "test_forecast_rows_per_model": len(test), "seed": seed,
    }
    df.to_csv(out / "history.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "backtest.csv", index=False)
    future.to_csv(out / "future.csv", index=False)
    importance.to_csv(out / "feature_importance.csv", index=False)
    (out / "summary.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata
