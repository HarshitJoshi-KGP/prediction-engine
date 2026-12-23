"""Streamlit demo: saved results on real Beijing data, plus live training on synthetic data."""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mixreg import MixedRegression, mae  # noqa: E402
from mixreg.data import FEATURES, make_synthetic_aqi, train_val_test_split  # noqa: E402

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
MODELS = ["Ridge", "Mixed regression", "Gradient boosting"]
SCALE = alt.Scale(domain=MODELS, range=[ORANGE, BLUE, GREEN])

st.set_page_config(page_title="Probabilistic Prediction Engine", page_icon="🌫️", layout="wide")
st.title("Probabilistic Prediction Engine")
st.caption("A mixture of linear regressions, with an SVM that picks which one handles each sample.")
real, live = st.tabs(["Real data: Beijing ozone", "Train it live"])


@st.cache_data
def load_results():
    folder = ROOT / "outputs/beijing"
    return json.loads((folder / "results.json").read_text()), pd.read_csv(folder / "stations.csv")


@st.cache_data(show_spinner="Training...")
def train(k: int, optimizer: str, noise: float, n: int):
    df = make_synthetic_aqi(n=n, noise=noise)
    X, y = df[FEATURES].to_numpy(), df["o3"].to_numpy()
    (Xtr, ytr), _, (Xte, yte) = train_val_test_split(X, y)
    model = MixedRegression(n_components=k, optimizer=optimizer).fit(Xtr, ytr)
    preds = {
        "Ridge": Ridge().fit(Xtr, ytr).predict(Xte),
        "Mixed regression": model.predict(Xte),
        "Gradient boosting": HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr).predict(Xte),
    }
    return {
        "scores": {name: mae(yte, p) for name, p in preds.items()},
        "actual": yte,
        "predicted": preds["Mixed regression"],
        "expert": model.route(Xte) + 1,
        "weights": model.W_[:, :-1],
        "objective": model.trace_.objective,
        "routing": model.gate_accuracy(Xte, yte),
    }


with real:
    results, stations = load_results()
    others = stations[~stations["tuned_here"]]
    a, b, c = st.columns(3)
    a.metric("Mixed regression, test MAE", f"{others['mixed_mae'].mean():.2f} µg/m³")
    b.metric("Lower error than ridge", f"{others['mixed_vs_ridge_pct'].mean():.0f}%")
    c.metric("Gradient boosting, test MAE", f"{others['boosting_mae'].mean():.2f} µg/m³")
    st.caption("Means over 11 stations that played no part in tuning. Gradient boosting is more accurate at every station.")

    long = stations.rename(
        columns={"ridge_mae": "Ridge", "mixed_mae": "Mixed regression", "boosting_mae": "Gradient boosting"}
    ).melt("station", MODELS, "model", "MAE")
    st.subheader("Test error by station")
    st.altair_chart(
        alt.Chart(long).mark_circle(size=90, opacity=1).encode(
            x=alt.X("MAE:Q", title="Test MAE (µg/m³)", scale=alt.Scale(zero=False)),
            y=alt.Y("station:N", title=None, sort="x"),
            color=alt.Color("model:N", scale=SCALE, title=None, legend=alt.Legend(orient="top")),
            tooltip=["station", "model", alt.Tooltip("MAE:Q", format=".2f")],
        ),
        width="stretch",
    )

    st.subheader("How many regressors?")
    sweep = pd.DataFrame(results["sweep"]).rename(
        columns={"val_mae": "SVM routing", "oracle_val_mae": "Perfect routing (needs the answer)"}
    )
    curve = sweep.melt("K", ["SVM routing", "Perfect routing (needs the answer)"], "routing", "MAE")
    lines = alt.Chart(curve).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("K:Q", title="Number of regressors K"),
        y=alt.Y("MAE:Q", title="Validation MAE (µg/m³)"),
        color=alt.Color("routing:N", scale=alt.Scale(range=[ORANGE, BLUE]), title=None, legend=alt.Legend(orient="top")),
        tooltip=["K", "routing", alt.Tooltip("MAE:Q", format=".2f")],
    )
    knee = alt.Chart(pd.DataFrame({"K": [results["k_knee"]]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(x="K:Q")
    st.altair_chart(lines + knee, width="stretch")
    st.caption(f"Dashed line: the chosen K = {results['k_knee']}. The gap between the curves is the cost of routing mistakes.")
    with st.expander("Table"):
        st.dataframe(stations, hide_index=True)

with live:
    st.write("Synthetic data with five hidden groups, each with its own linear rule. It is built to suit this model, "
             "so it shows how the method works, not how accurate it is on real data.")
    c1, c2, c3, c4 = st.columns(4)
    k = c1.slider("Regressors (K)", 1, 8, 5)
    optimizer = c2.selectbox("Training", ["em", "alt"], format_func={"em": "EM (soft)", "alt": "Alternating (hard)"}.get)
    noise = c3.slider("Noise", 0.5, 10.0, 2.5, 0.5)
    n = c4.select_slider("Samples", [1000, 2000, 3000, 5000], 3000)
    out = train(k, optimizer, noise, n)
    for col, name in zip(st.columns(4), MODELS):
        col.metric(f"{name}, test MAE", f"{out['scores'][name]:.2f}")
    st.caption(f"The SVM picks the best regressor for {out['routing']:.0%} of test samples.")

    left, right = st.columns(2)
    points = pd.DataFrame({"actual": out["actual"], "predicted": out["predicted"], "regressor": out["expert"]})
    lo, hi = float(points[["actual", "predicted"]].min().min()), float(points[["actual", "predicted"]].max().max())
    show = left.selectbox("Show samples sent to", ["All"] + [f"Regressor {i}" for i in range(1, k + 1)])
    if show != "All":
        points = points[points["regressor"] == int(show.split()[-1])]
    scatter = alt.Chart(points).mark_circle(size=35, opacity=0.5, color=BLUE).encode(
        x=alt.X("actual:Q", title="Actual", scale=alt.Scale(domain=[lo, hi])),
        y=alt.Y("predicted:Q", title="Predicted", scale=alt.Scale(domain=[lo, hi])),
        tooltip=["regressor", alt.Tooltip("actual:Q", format=".1f"), alt.Tooltip("predicted:Q", format=".1f")],
    )
    diagonal = alt.Chart(pd.DataFrame({"v": [lo, hi]})).mark_line(color="#9c9c9c", strokeDash=[4, 4]).encode(x="v:Q", y="v:Q")
    left.altair_chart(diagonal + scatter, width="stretch")

    weights = pd.DataFrame(out["weights"], columns=FEATURES)
    weights["regressor"] = np.arange(1, k + 1)
    limit = float(np.abs(out["weights"]).max())
    right.markdown("**What each regressor learned** (effect of one standard deviation)")
    right.altair_chart(
        alt.Chart(weights.melt("regressor", FEATURES, "feature", "weight")).mark_rect().encode(
            x=alt.X("feature:N", title=None, sort=FEATURES),
            y=alt.Y("regressor:O", title="Regressor"),
            color=alt.Color("weight:Q", title="Weight",
                            scale=alt.Scale(domain=[-limit, 0, limit], range=[ORANGE, "#e7e7e7", BLUE])),
            tooltip=["regressor", "feature", alt.Tooltip("weight:Q", format=".2f")],
        ),
        width="stretch",
    )
