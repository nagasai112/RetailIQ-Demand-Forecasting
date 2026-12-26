"""Launch with: python -m streamlit run app.py"""
import json
import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from retailiq.metrics import score

ROOT = Path(__file__).resolve().parent
TEAL, INK, GOLD, MUTED = "#147D73", "#183E49", "#C17F35", "#6E8791"
st.set_page_config(page_title="RetailIQ | Demand forecasting", layout="wide", page_icon="📈")

st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1280px;}
[data-testid="stMetric"] {background:#F1F5F5;border:1px solid #E0E9E8;
padding:14px 18px;border-radius:12px;}
[data-testid="stMetricValue"] {font-weight:650;}
h1,h2,h3 {letter-spacing:-0.025em;}
</style>""", unsafe_allow_html=True)


@st.cache_data
def read_run(folder, revision):
    path = Path(folder)
    meta = json.loads((path / "summary.json").read_text())
    frames = {name: pd.read_csv(path / f"{name}.csv", parse_dates=["date"] if name in {"backtest","future","history"} else None,
                                  dtype={"store_id":str,"item_id":str,"series":str} if name in {"backtest","future","history"} else None)
              for name in ["history","metrics","backtest","future","feature_importance"]}
    return meta, frames


def chart_layout(fig, y_title):
    fig.update_layout(template="plotly_white", height=365, margin=dict(l=12,r=18,t=16,b=12),
                      xaxis_title=None, yaxis_title=y_title, legend=dict(orientation="h",y=1.1),
                      font=dict(family="Arial",color=INK), hovermode="x unified")
    fig.update_yaxes(rangemode="tozero", gridcolor="#E7EEEE")
    return fig


default = ROOT / "outputs" / "run"
folder = default
if not (folder / "summary.json").exists():
    st.warning("Run the Kaggle M5 notebook through section 5, then refresh this page.")
    st.stop()
meta, f = read_run(str(folder), (folder/"summary.json").stat().st_mtime_ns)
history, metrics, backtest, future, importance = [f[k] for k in ("history","metrics","backtest","future","feature_importance")]
winner = meta["winner"]

st.sidebar.markdown("### Forecast scope")
store = st.sidebar.selectbox("Store", ["All stores", *sorted(history.store_id.unique())])
scope = history if store == "All stores" else history[history.store_id == store]
item = st.sidebar.selectbox("Product", ["All products", *sorted(scope.item_id.unique())])
days = st.sidebar.slider("History to display (days)", 28, min(180, history.date.nunique()), min(84, history.date.nunique()))
model = st.sidebar.selectbox("Backtest model", meta["models"], index=meta["models"].index(winner))
st.sidebar.divider()
st.sidebar.caption(f"Model selected on validation RMSE: {winner}")
st.sidebar.caption(f"History ends {meta['history_end']}. Forecasts are units of sales, not revenue.")


def select(frame):
    if store != "All stores":
        frame = frame[frame.store_id == store]
    if item != "All products":
        frame = frame[frame.item_id == item]
    return frame


st.title("RetailIQ")
st.caption("Demand forecasting / Model benchmarking / Retail analytics")
st.caption(f"Dataset: {meta['dataset']}")
st.markdown(f"**{meta['history_start']} — {meta['history_end']}** · {meta['series']:,} store–product series · {meta['horizon']}-day horizon")

hist_filter = select(history)
future_filter = select(future)
test_filter = select(backtest[(backtest.split == "Test") & (backtest.model == model)])
st.subheader("Demand outlook")
columns = st.columns(4)
recent = hist_filter[hist_filter.date > history.date.max() - pd.Timedelta(days=meta["horizon"])]
with columns[0]:
    st.metric("Historical records (all)", f"{meta['records']:,}")
with columns[1]:
    st.metric(f"Forecast · {meta['horizon']} days", f"{future_filter.prediction.sum():,.0f} units")
with columns[2]:
    prev = recent.sales.sum()
    st.metric("Prior-period sales", f"{prev:,.0f} units")
with columns[3]:
    local_rmse = score(test_filter.actual, test_filter.prediction)["RMSE"]
    st.metric(f"Test RMSE · {model}", f"{local_rmse:.2f}")

tab1, tab2, tab3 = st.tabs(["Forecast & backtest", "Model comparison", "Explore historical data"])
with tab1:
    st.markdown("#### Expected daily sales")
    daily = hist_filter[hist_filter.date > history.date.max() - pd.Timedelta(days=days)].groupby("date").sales.sum()
    plan = future_filter.groupby("date").prediction.sum()
    fig = go.Figure()
    fig.add_scatter(x=daily.index,y=daily.values,name="Observed sales",line=dict(color=INK,width=2.5))
    fig.add_scatter(x=[daily.index[-1], *plan.index],y=[daily.iloc[-1], *plan.values],name=f"{winner} forecast",
                    line=dict(color=TEAL,width=3,dash="dash"))
    chart_layout(fig,"Units per day")
    st.plotly_chart(fig, width="stretch")
    st.caption("Future predictions are generated recursively from the final observed date. No future actuals are used.")
    st.download_button("Download selected future forecasts", future_filter.drop(columns="series").to_csv(index=False),
                       file_name="retailiq_future.csv", mime="text/csv")
    st.markdown(f"#### Held-out test: {model}")
    actual = test_filter.groupby("date")[["actual","prediction"]].sum().reset_index()
    fig2 = go.Figure()
    for col, color, dash in [("actual",INK,"solid"),("prediction",GOLD,"dash")]:
        fig2.add_scatter(x=actual.date,y=actual[col],name=col.title(),line=dict(color=color,width=2.5,dash=dash))
    st.plotly_chart(chart_layout(fig2,"Units per day"),width="stretch")
    st.caption("Chart sums selected series by day. RMSE above is calculated at the individual store–product–day level.")
with tab2:
    st.markdown("#### Benchmark across all store–product series")
    st.caption("Validation chooses the model. The final test is a later, non-overlapping 28-day window (or the configured horizon).")
    period = st.radio("Evaluation window", ["Validation","Test"], horizontal=True, index=1)
    subset = metrics[metrics.split == period].sort_values("RMSE")
    fig = px.bar(subset,x="RMSE",y="model",orientation="h",text_auto=".2f",
                 color="model",color_discrete_map={name:TEAL if name == winner else MUTED for name in meta["models"]})
    fig.update_layout(template="plotly_white",showlegend=False,height=315,margin=dict(l=10,r=40,t=10,b=10),
                      yaxis={"categoryorder":"total descending","title":None},xaxis_title="RMSE · lower is better")
    fig.update_traces(textposition="outside",cliponaxis=False)
    st.plotly_chart(fig,width="stretch")
    st.dataframe(subset.drop(columns="split").round(3),hide_index=True,width="stretch")
    change = meta["rmse_reduction_vs_naive_pct"]
    if change is not None:
        st.markdown(f"**Validation-selected model:** {winner}. Test RMSE {meta['test_rmse']:.3f} vs naive {meta['naive_test_rmse']:.3f} ({change:+.2f}% RMSE reduction).")
    st.caption("MAPE excludes zero-actual rows; WMAPE divides total absolute error by total absolute actual demand. Undefined values appear blank.")
    if not importance.empty:
        st.markdown("#### Model-native feature importance")
        ranked = importance.nlargest(10,"importance")
        imp = px.bar(ranked,x="importance",y="feature",orientation="h",color_discrete_sequence=[TEAL])
        imp.update_layout(template="plotly_white",height=320,margin=dict(l=10,t=10,r=10,b=10),
                          yaxis={"categoryorder":"total ascending","title":None})
        st.plotly_chart(imp,width="stretch")
        st.caption("Native tree importance is model-specific, not causal and not SHAP.")
    else:
        st.caption("Tree feature importance is unavailable because the selected model is not a tree model.")
    st.download_button("Download evaluation metrics",metrics.to_csv(index=False),file_name="retailiq_metrics.csv",mime="text/csv")
with tab3:
    st.markdown("#### Typical sales by weekday")
    day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    weekday = hist_filter.assign(weekday=hist_filter.date.dt.day_name()).groupby("weekday").sales.mean().reindex(day_order)
    bars = px.bar(x=weekday.index,y=weekday.values,color_discrete_sequence=[TEAL])
    bars.update_layout(template="plotly_white",height=300,xaxis_title=None,yaxis_title="Average units per series/day")
    st.plotly_chart(bars,width="stretch")
    st.markdown("#### Sample of historical records")
    st.dataframe(hist_filter.drop(columns="series").sort_values("date",ascending=False).head(200),hide_index=True,width="stretch")
    st.caption("Data source and evaluation scope are recorded in summary.json.")
