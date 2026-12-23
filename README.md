# Probabilistic Prediction Engine

[![tests](https://github.com/HarshitJoshi-KGP/prediction-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/HarshitJoshi-KGP/prediction-engine/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://lb7ay6fzz87pnhyvi5jnmc.streamlit.app/)

Estimates ozone (O₃) with a **mixture of linear regressions**: K simple regressors, each
owning part of the data, and an SVM that decides which one handles a new sample. Built from
scratch on NumPy, with two training algorithms (alternating minimisation and EM).

## Results on real data

Hourly readings from Beijing monitoring stations, March 2013 to February 2017
([UCI dataset](https://doi.org/10.24432/C5RK5G)). Oldest 60% of hours train, next 20%
validate, newest 20% test. Errors are test MAE in µg/m³.

| Model | Aotizhongxin (tuned here) | Mean of 11 other stations |
|---|---|---|
| Ridge (one linear model) | 28.44 | 26.40 |
| **Mixed regression, K=3, EM** | **19.28** | **17.33** |
| Gradient boosting (scikit-learn) | 17.77 | 14.97 |

* K and all hyper-parameters were chosen on one station and applied unchanged to the other
  11. The improvement over ridge there is **34% on average, and 31% to 40% at every station**
  ([per-station table](outputs/beijing/stations.csv)).
* **Gradient boosting is more accurate at every station.** Three linear models recover most
  of its gain over ridge and stay readable as coefficients, but they do not beat it.
* The split matters. On the same station a random split makes errors look much lower,
  partly because neighbouring hours are nearly identical and leak from test into training.

![MAE against K](outputs/beijing/mae_vs_k.png)

## Dashboard

```
pip install -r requirements.txt
streamlit run app.py
```

Browse the Beijing results station by station, or train the model live on synthetic data and see what
each regressor learned. To host it on Streamlit Community Cloud, set the main file to `app.py`. No secrets needed.

![Dashboard](docs/dashboard.png)

## How it works

```
y ≈ w_z · x + b_z        z = which of K regressors owns this sample (hidden)
```

1. **Train the regressors.** `z` is unknown, so it is learned together with the weights:
   * **ALT**: fit each regressor on its samples, reassign every sample to the regressor with
     the lowest squared error, repeat.
   * **EM**: soft assignments, weighted ridge fits, and per-component noise and mixing weights.
2. **Train the router.** At prediction time `y` is unknown, so an RBF-SVM learns
   `x → regressor` from the final training assignments.
3. **Choose K** at the knee of the validation-error curve (`knee.py`), then pick the
   optimiser and hyper-parameters on validation error.

## Run

```
pip install -r requirements.txt
python -m pytest

python scripts/run_experiment.py                      # synthetic data, about 30 s
python scripts/fetch_beijing.py --station all         # download the real data (8 MB)
python scripts/run_experiment.py --csv data/beijing_Aotizhongxin.csv --split time --out outputs/beijing
python scripts/evaluate_stations.py                   # all 12 stations
```

For your own data, pass any numeric CSV with `--csv file.csv --target column`. Use
`--split time` if the rows are in time order. Text columns and rows with gaps are dropped.

## Synthetic data

The default run uses generated data with five hidden regimes, to test whether the method
recovers structure that is known to exist. Test MAE is 4.26, against 11.25 for ridge and 7.48
for gradient boosting. The data is built to suit this model, so it is a sanity check, not
evidence of real-world accuracy.

## Limitations

* It estimates O₃ from other readings in the **same hour**. It is not a forecast.
* Routing is the bottleneck: choosing the best regressor for every sample with hindsight would
  give a far lower error (the dashed line in the plot).
* The knee favours a small model. On the real data, validation error keeps falling slowly up
  to K=16.
* One random seed. The spread across stations is reported instead of confidence intervals.

## Data credit

Chen, S. (2017). *Beijing Multi-Site Air Quality*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5RK5G. The data is downloaded by the script, not stored here.
