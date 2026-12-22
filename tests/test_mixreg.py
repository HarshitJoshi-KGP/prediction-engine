import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from mixreg import MixedRegression, find_knee, improvement_pct, mae
from mixreg.data import load_csv, make_synthetic_aqi, prepare_beijing, time_split, train_val_test_split


@pytest.fixture(scope="module")
def splits():
    df = make_synthetic_aqi(n=2500, seed=1)
    X = df.drop(columns=["o3", "true_regime"]).to_numpy()
    return train_val_test_split(X, df["o3"].to_numpy(), seed=1)


def test_knee_on_elbow_curve():
    ks = np.arange(1, 11)
    curve = 10 * np.exp(-0.9 * ks) + 1.0
    assert 1 <= ks[find_knee(ks, curve)] <= 4


def test_knee_falls_back_to_argmin_on_non_convex():
    ks = [1, 2, 3, 4]
    assert find_knee(ks, [1.0, 2.0, 3.0, 4.0]) == 0


def test_improvement_pct():
    assert improvement_pct(20.0, 15.0) == pytest.approx(25.0)
    assert improvement_pct(10.0, 12.0) == pytest.approx(-20.0)  # worse than baseline


def test_k1_matches_ridge(splits):
    (Xtr, ytr), _, (Xte, yte) = splits
    m = MixedRegression(n_components=1, ridge=1e-3).fit(Xtr, ytr)
    r = Ridge(alpha=1e-3).fit(Xtr, ytr)
    assert mae(yte, m.predict(Xte)) == pytest.approx(mae(yte, r.predict(Xte)), rel=0.05)


def test_alt_beats_linear_baseline(splits):
    (Xtr, ytr), _, (Xte, yte) = splits
    lin = mae(yte, Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte))
    m = MixedRegression(n_components=5, optimizer="alt", random_state=1).fit(Xtr, ytr)
    assert mae(yte, m.predict(Xte)) < 0.8 * lin


def test_em_runs_and_beats_linear(splits):
    (Xtr, ytr), _, (Xte, yte) = splits
    lin = mae(yte, Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte))
    m = MixedRegression(n_components=5, optimizer="em", random_state=1).fit(Xtr, ytr)
    assert mae(yte, m.predict(Xte)) < lin
    assert m.trace_.n_iter >= 1


def test_alt_objective_non_increasing(splits):
    (Xtr, ytr), _, _ = splits
    m = MixedRegression(n_components=4, optimizer="alt", n_init=1, random_state=0).fit(Xtr, ytr)
    obj = np.array(m.trace_.objective)
    assert np.all(np.diff(obj) <= 1e-6 * obj[0] + 1e-9)


@pytest.mark.parametrize("opt", ["alt", "em"])
def test_optimizers_iterate_more_than_once(splits, opt):
    # regression test: an inf-vs-inf tolerance check once made both stop after 1 pass
    (Xtr, ytr), _, _ = splits
    m = MixedRegression(n_components=5, optimizer=opt, n_init=1, random_state=0).fit(Xtr, ytr)
    assert m.trace_.n_iter > 1


def test_oracle_routing_is_lower_bound(splits):
    (Xtr, ytr), _, (Xte, yte) = splits
    m = MixedRegression(n_components=4, random_state=0).fit(Xtr, ytr)
    assert mae(yte, m.predict_oracle(Xte, yte)) <= mae(yte, m.predict(Xte)) + 1e-9
    assert 0.0 <= m.gate_accuracy(Xte, yte) <= 1.0


def test_predict_shape_and_determinism(splits):
    (Xtr, ytr), _, (Xte, _) = splits
    a = MixedRegression(n_components=3, random_state=7).fit(Xtr, ytr).predict(Xte)
    b = MixedRegression(n_components=3, random_state=7).fit(Xtr, ytr).predict(Xte)
    assert a.shape == (len(Xte),)
    np.testing.assert_allclose(a, b)


def test_invalid_optimizer():
    with pytest.raises(ValueError):
        MixedRegression(optimizer="sgd")


def test_load_csv_roundtrip(tmp_path):
    df = make_synthetic_aqi(n=50, seed=0)
    p = tmp_path / "a.csv"
    df.to_csv(p, index=False)
    X, y, names = load_csv(str(p), "o3")
    assert X.shape == (50, 8) and len(y) == 50 and "true_regime" not in names
    with pytest.raises(KeyError):
        load_csv(str(p), "nope")


def test_time_split_never_trains_on_the_future():
    t = np.arange(100)
    (tr, _), (va, _), (te, _) = time_split(t.reshape(-1, 1), t)
    assert (len(tr), len(va), len(te)) == (60, 20, 20)
    assert tr.max() < va.min() and va.max() < te.min()


def test_random_split_is_disjoint_and_complete():
    t = np.arange(101)
    parts = [ys for _, ys in train_val_test_split(t.reshape(-1, 1), t, seed=3)]
    assert sorted(np.concatenate(parts)) == list(t)


def test_prepare_beijing_orders_encodes_and_drops_missing():
    row = {"year": 2013, "month": 3, "day": 1, "PM2.5": 4, "PM10": 4, "SO2": 4, "NO2": 7, "CO": 300, "O3": 77,
           "TEMP": -0.7, "PRES": 1023, "DEWP": -18.8, "RAIN": 0, "wd": "N", "WSPM": 4.4, "station": "X"}
    raw = pd.DataFrame([
        {**row, "hour": 6, "wd": "E", "O3": 70},
        {**row, "hour": 0},
        {**row, "hour": 1, "wd": np.nan},
        {**row, "hour": 2, "O3": np.nan},
    ])
    df = prepare_beijing(raw)
    assert list(df["o3"]) == [77, 70]  # time order; rows with a missing reading are gone
    assert df.loc[0, ["hour_sin", "hour_cos"]].tolist() == pytest.approx([0, 1])
    assert df.loc[1, ["hour_sin", "hour_cos"]].tolist() == pytest.approx([1, 0], abs=1e-12)
    assert df.loc[1, ["wind_sin", "wind_cos"]].tolist() == pytest.approx([1, 0], abs=1e-12)
    assert "pm25" in df and df.shape[1] == 17
