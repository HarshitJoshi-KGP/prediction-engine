#!/usr/bin/env python
"""Check that one configuration holds up at every station.

K and the hyper-parameters come from a finished run_experiment.py results file, tuned on
one station. They are applied unchanged to every data/beijing_*.csv, each with its own
chronological split, so the other stations play no part in choosing them.

Usage:
    python scripts/fetch_beijing.py --station all
    python scripts/evaluate_stations.py
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from mixreg import MixedRegression, improvement_pct, mae
from mixreg.data import load_csv, time_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="outputs/beijing/results.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs/beijing/stations.csv")
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = json.load(f)
    params, tuned_on = {"n_components": cfg["k_knee"], **cfg["tuned"]["params"]}, cfg["data"]
    files = sorted(glob.glob(os.path.join(a.data, "beijing_*.csv")))
    if not files:
        raise SystemExit("no station files: run scripts/fetch_beijing.py --station all first")

    rows = []
    for path in files:
        X, y, _ = load_csv(path, "o3")
        (Xtr, ytr), _, (Xte, yte) = time_split(X, y)
        ridge = mae(yte, Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte))
        boost = mae(yte, HistGradientBoostingRegressor(random_state=0).fit(Xtr, ytr).predict(Xte))
        mixed = mae(yte, MixedRegression(random_state=0, **params).fit(Xtr, ytr).predict(Xte))
        rows.append({
            "station": os.path.basename(path)[len("beijing_"):-len(".csv")],
            "tuned_here": os.path.basename(path) == tuned_on,
            "ridge_mae": ridge, "mixed_mae": mixed, "boosting_mae": boost,
            "mixed_vs_ridge_pct": improvement_pct(ridge, mixed),
        })
    df = pd.DataFrame(rows)
    df.round(3).to_csv(a.out, index=False)
    print(params)
    print(df.round(2).to_string(index=False))
    held = df[~df["tuned_here"]]
    print(f"\n{len(held)} stations not used for tuning: mean MAE ridge {held.ridge_mae.mean():.2f}, "
          f"mixed {held.mixed_mae.mean():.2f}, boosting {held.boosting_mae.mean():.2f}; "
          f"improvement vs ridge {held.mixed_vs_ridge_pct.min():.1f}% to {held.mixed_vs_ridge_pct.max():.1f}%, "
          f"mean {held.mixed_vs_ridge_pct.mean():.1f}%")


if __name__ == "__main__":
    main()
