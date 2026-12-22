#!/usr/bin/env python
"""End-to-end experiment: baselines -> K sweep -> knee point -> ALT vs EM -> tuning.

Usage:
    python scripts/run_experiment.py                      # synthetic data
    python scripts/run_experiment.py --csv data/beijing_Aotizhongxin.csv --split time --out outputs/beijing
    python scripts/run_experiment.py --quick              # small, fast run
"""

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from mixreg import MixedRegression, find_knee, improvement_pct, mae
from mixreg.data import load_csv, make_synthetic_aqi, time_split, train_val_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--target", default="o3")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["random", "time"], default="random",
                    help="use 'time' when rows are in time order")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="outputs/synthetic")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.csv:
        X, y, names = load_csv(a.csv, a.target)
        source = os.path.basename(a.csv)
    else:
        df = make_synthetic_aqi(n=1500 if a.quick else a.n, seed=a.seed)
        y = df["o3"].to_numpy()
        X = df.drop(columns=["o3", "true_regime"]).to_numpy()
        source = "synthetic (NOT real AQI data)"
    split = time_split(X, y) if a.split == "time" else train_val_test_split(X, y, seed=a.seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split
    print(f"data: {source} | train/val/test = {len(ytr)}/{len(yva)}/{len(yte)}")

    res = {"data": source, "split": a.split, "n_train_val_test": [len(ytr), len(yva), len(yte)]}

    # 1. baselines ---------------------------------------------------------
    lin = Ridge(alpha=1.0).fit(Xtr, ytr)
    gbr = HistGradientBoostingRegressor(random_state=a.seed).fit(Xtr, ytr)
    base = {"ridge_test_mae": mae(yte, lin.predict(Xte)), "hist_gb_test_mae": mae(yte, gbr.predict(Xte))}
    res["baselines"] = base
    print("baselines:", {k: round(v, 3) for k, v in base.items()})

    # 2. K sweep (ALT-opt) + knee point on validation MAE -------------------
    ks = [1, 2, 3, 4, 6, 8] if a.quick else [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
    sweep = []
    for k in ks:
        m = MixedRegression(n_components=k, optimizer="alt", random_state=a.seed).fit(Xtr, ytr)
        row = {
            "K": k,
            "val_mae": mae(yva, m.predict(Xva)),
            "test_mae": mae(yte, m.predict(Xte)),
            "oracle_val_mae": mae(yva, m.predict_oracle(Xva, yva)),
            "iters": m.trace_.n_iter,
        }
        sweep.append(row)
        print(f"  K={k:<3d} val MAE={row['val_mae']:.3f}  test MAE={row['test_mae']:.3f}  iters={row['iters']}")
    val_curve = [r["val_mae"] for r in sweep]
    knee_idx = find_knee(ks, val_curve)
    k_knee = ks[knee_idx]
    res["sweep"], res["k_knee"], res["k_best_val"] = sweep, k_knee, ks[val_curve.index(min(val_curve))]
    print(f"knee point: K={k_knee} (best raw val MAE at K={res['k_best_val']})")

    plt.figure(figsize=(6, 4))
    plt.plot(ks, val_curve, "o-", label="validation MAE")
    plt.plot(ks, [r["oracle_val_mae"] for r in sweep], "s--", alpha=0.5, label="oracle routing (diagnostic)")
    plt.axvline(k_knee, color="red", ls=":", label=f"knee K={k_knee}")
    plt.xlabel("number of regressors K")
    plt.ylabel("MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "mae_vs_k.png"), dpi=130)

    # 3. ALT-opt vs EM-opt at the knee --------------------------------------
    cmp = {}
    for opt in ("alt", "em"):
        m = MixedRegression(n_components=k_knee, optimizer=opt, random_state=a.seed).fit(Xtr, ytr)
        cmp[opt] = {
            "val_mae": mae(yva, m.predict(Xva)),
            "test_mae": mae(yte, m.predict(Xte)),
            "iters": m.trace_.n_iter,
            "fit_seconds": round(m.trace_.seconds, 3),
            "converged": m.trace_.converged,
        }
    res["alt_vs_em"] = cmp
    print("ALT vs EM at knee:", json.dumps(cmp, indent=1))

    # 4. optimiser + hyper-parameter search on validation MAE ----------------
    grid = {"optimizer": ["alt", "em"], "svm_C": [1, 10, 100], "svm_gamma": ["scale", 0.05, 0.3], "ridge": [1e-3, 1e-1]}
    if a.quick:
        grid.update(svm_C=[1, 10], svm_gamma=["scale"], ridge=[1e-3])
    best = None
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        m = MixedRegression(n_components=k_knee, random_state=a.seed, **params).fit(Xtr, ytr)
        v = mae(yva, m.predict(Xva))
        if best is None or v < best[0]:
            best = (v, params, m)
    final = best[2]
    test_mae = mae(yte, final.predict(Xte))
    res["tuned"] = {
        "params": best[1],
        "val_mae": best[0],
        "test_mae": test_mae,
        "gate_accuracy_test": final.gate_accuracy(Xte, yte),
    }
    res["improvement_vs_ridge_pct"] = improvement_pct(base["ridge_test_mae"], test_mae)
    res["improvement_vs_hist_gb_pct"] = improvement_pct(base["hist_gb_test_mae"], test_mae)
    print(
        f"tuned model: test MAE {test_mae:.3f} vs ridge {base['ridge_test_mae']:.3f} "
        f"({res['improvement_vs_ridge_pct']:+.1f}%) vs boosting {base['hist_gb_test_mae']:.3f} "
        f"({res['improvement_vs_hist_gb_pct']:+.1f}%)"
    )

    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(f"saved {a.out}/results.json and {a.out}/mae_vs_k.png")


if __name__ == "__main__":
    main()
