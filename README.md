# RetailIQ | Walmart demand forecasting

How well can four weeks of daily sales be forecast from past demand alone? RetailIQ compares five forecasting methods on a Walmart M5 sample and presents their forecasts in a Streamlit dashboard.

**LightGBM reduced held-out RMSE by 18.69% against the last-day baseline.** Its advantage over a seven-day moving average was only 0.001 RMSE at the displayed precision. This makes the moving average a useful benchmark for future experiments.

## Experiment

| Sample | Scope |
| --- | --- |
| Historical sales | 21,900 daily observations across 30 store–product pairs |
| Dates | 24 May 2014 – 22 May 2016, covering 730 days |
| Validation | 28 days immediately before the test period |
| Test | Final 28 observed days, 840 predictions per model |
| Future forecast | 28 days, 1,112 projected units across the sample |

The pipeline selects the lowest validation RMSE, refits each model on the training and validation periods, then scores predictions on the held-out test period. It refits the selected model on all available history to forecast the next 28 days. During each forecast, predictions feed subsequent lag features so the model never sees actual sales from later in the forecast window.

## Held-out results

| Method | RMSE | MAE | MAPE | WMAPE |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | **2.065** | **1.043** | 71.625% | **87.209%** |
| LightGBM | 2.120 | 1.064 | 67.766% | 88.901% |
| 7-day moving average | 2.121 | 1.044 | **62.882%** | 87.266% |
| Linear regression | 2.341 | 1.277 | 79.122% | 106.698% |
| Last-day naive | 2.608 | 1.199 | 69.064% | 100.199% |

LightGBM won on validation. XGBoost recorded the lowest test RMSE. The selection stayed fixed to avoid tuning against the test set. The reported reduction uses unrounded scores from the dashboard.

RMSE and MAE are in units per store–product day. MAPE excludes days with zero actual sales. WMAPE divides total absolute error by total actual sales. The high percentage errors and single test window limit how broadly these results can be applied.

## Features and tools

The three regressors share 14 numeric features and one-hot encoded store–product identity.

- Sales lags of 1, 7, 14 and 28 days
- Means and standard deviations over the previous 7 and 28 days
- Cyclical weekday and month encodings, weekend flag and time trend

The Python pipeline uses pandas, NumPy, scikit-learn, LightGBM and XGBoost. The Streamlit dashboard uses Plotly to explore store and product forecasts, compare test predictions with observed demand and inspect feature importance.

## Reproduce the experiment

Use Python 3.11 or 3.12. Download the [Kaggle M5 Accuracy data](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and put the two original files in these locations.

```text
data/m5/calendar.csv
data/m5/sales_train_evaluation.csv
```

From the repository root, run the commands below in your Python environment.

```bash
python -m pip install -r requirements.txt
python train.py --source m5 --max-series 30 --days 730 --seed 42 --horizon 28
python -m streamlit run app.py
```

For the interactive walkthrough, open [the Jupyter notebook](notebooks/01_walkthrough.ipynb) in the same environment. On Windows, Open_Dashboard.bat launches the dashboard after training.

The pipeline writes metrics, backtests, future forecasts and a run summary to `outputs/run/`. Raw data and local outputs are excluded from version control. This sample uses pooled error metrics and does not reproduce the official M5 leaderboard scoring procedure.

Run the tests with `python -m unittest discover -s tests -v`.

## Further experiments

Evaluate several rolling forecast windows, add a weekly seasonal baseline, and measure how pricing features affect forecasts when prices are known in advance.

## References and attribution

This implementation was generated with AI assistance as a learning project, using the following repositories as conceptual references. It is not a fork or a direct copy of their code.

- [subhnyk / demand-forecasting-and-inventory-optimization](https://github.com/subhnyk/demand-forecasting-and-inventory-optimization): retail forecasting problem, baselines, lag/rolling features, boosting-model comparison and error metrics.
- [Nixtla / MLForecast](https://github.com/Nixtla/mlforecast): global machine-learning forecasting and temporal feature patterns.
- [LightGBM](https://github.com/lightgbm-org/LightGBM) and [XGBoost](https://github.com/dmlc/xgboost): regression libraries used in this implementation.
- [M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy): Walmart dataset, subject to its own terms.

