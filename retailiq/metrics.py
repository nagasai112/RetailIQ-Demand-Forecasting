"""Metrics for store-item-day forecasts. Zero actuals: exclude from MAPE only."""
import numpy as np


def score(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(a) == 0 or a.shape != p.shape:
        raise ValueError("Actual and prediction arrays must match and be nonempty.")
    error = a - p
    nonzero = a != 0
    total = np.abs(a).sum()
    return {
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "MAE": float(np.mean(np.abs(error))),
        "MAPE": float(100*np.mean(np.abs(error[nonzero]/a[nonzero]))) if nonzero.any() else None,
        "WMAPE": float(100*np.abs(error).sum()/total) if total else None,
    }


def improvement(baseline, model):
    return 100*(baseline-model)/baseline if baseline > 0 else None
