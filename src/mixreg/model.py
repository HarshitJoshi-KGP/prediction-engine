"""Mixed linear regression with an auxiliary SVM gate.

Model
-----
y ~ sum_k 1[z = k] * (w_k . x + b_k)

K linear regressors each own a region of feature space. At training time the
region of every sample is a latent variable, learned with one of two optimisers:

* ALT-opt: hard alternating minimisation. (1) fit every regressor on the samples
  currently assigned to it; (2) reassign each sample to the regressor with the
  smallest squared error. Repeat until assignments stop changing.
* EM-opt: Gaussian mixture of regressions. E-step computes soft responsibilities,
  M-step fits weighted ridge regressions and updates per-component noise and
  mixing weights.

At test time y is unknown, so the latent component cannot be read off the
residuals. An auxiliary RBF-SVM is trained on (x -> final assignment) and routes
unseen samples to a regressor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((X.shape[0], 1))])


def _ridge_fit(Xb: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, ridge: float = 1e-3):
    """(Weighted) ridge regression; the bias column is not penalised."""
    d = Xb.shape[1]
    reg = ridge * np.eye(d)
    reg[-1, -1] = 0.0
    if w is None:
        A = Xb.T @ Xb + reg
        b = Xb.T @ y
    else:
        Xw = Xb * w[:, None]
        A = Xb.T @ Xw + reg
        b = Xw.T @ y
    return np.linalg.solve(A + 1e-10 * np.eye(d), b)


@dataclass
class FitTrace:
    optimizer: str
    n_iter: int = 0
    converged: bool = False
    seconds: float = 0.0
    objective: list = field(default_factory=list)


class MixedRegression:
    def __init__(
        self,
        n_components: int = 4,
        optimizer: str = "alt",
        max_iter: int = 100,
        tol: float = 1e-5,
        ridge: float = 1e-3,
        svm_C: float = 10.0,
        svm_gamma="scale",
        max_svm_samples: int = 6000,
        n_init: int = 3,
        random_state: int = 0,
    ):
        if optimizer not in ("alt", "em"):
            raise ValueError("optimizer must be 'alt' or 'em'")
        self.n_components = n_components
        self.optimizer = optimizer
        self.max_iter = max_iter
        self.tol = tol
        self.ridge = ridge
        self.svm_C = svm_C
        self.svm_gamma = svm_gamma
        self.max_svm_samples = max_svm_samples
        self.n_init = n_init
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        t0 = time.perf_counter()
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        Xb = _add_bias(Xs)
        K = self.n_components
        rng = np.random.default_rng(self.random_state)

        best = None
        for j in range(max(1, self.n_init)):
            z0 = self._init_assignments(Xb, y, rng, first=(j == 0))
            if self.optimizer == "alt":
                W, z, trace = self._fit_alt(Xb, y, z0, rng)
            else:
                W, z, trace = self._fit_em(Xb, y, z0, rng)
            oracle = np.mean(np.abs(y - np.sum(Xb * W[z], axis=1)))
            if best is None or oracle < best[0]:
                best = (oracle, W, z, trace)

        _, self.W_, z, self.trace_ = best
        self.train_assignments_ = z
        self._fit_gate(Xs, z, rng)
        self.trace_.seconds = time.perf_counter() - t0
        return self

    def _init_assignments(self, Xb, y, rng, first):
        K, n = self.n_components, len(y)
        if K == 1:
            return np.zeros(n, dtype=int)
        if first:  # y-quantile style start: deterministic and usually a good basin
            km = KMeans(n_clusters=K, n_init=1, random_state=int(rng.integers(2**31 - 1)))
            return km.fit_predict(y.reshape(-1, 1)).astype(int)
        return rng.integers(0, K, size=n)

    def _reseed(self, Xb, y, W, k, rng, skip):
        """Re-initialise a starved component from the currently worst-fit samples."""
        d = Xb.shape[1]
        take = min(len(y), max(3 * d, 20))
        others = [i for i in range(W.shape[0]) if i != k and i not in skip]
        if others:
            res = np.min((y[:, None] - Xb @ W[others].T) ** 2, axis=1)
            idx = np.argsort(-res)[:take]
        else:
            idx = rng.choice(len(y), size=take, replace=False)
        return _ridge_fit(Xb[idx], y[idx], ridge=max(self.ridge, 1e-2)), idx

    def _fit_alt(self, Xb, y, z, rng):
        K, d = self.n_components, Xb.shape[1]
        W = np.zeros((K, d))
        trace = FitTrace("alt")
        prev = np.inf
        for it in range(self.max_iter):
            starved = set()
            for k in range(K):
                idx = z == k
                if idx.sum() < d:
                    starved.add(k)
                    continue
                W[k] = _ridge_fit(Xb[idx], y[idx], ridge=self.ridge)
            for k in sorted(starved):
                # skip other starved components: their weights are still stale
                W[k], _ = self._reseed(Xb, y, W, k, rng, skip=starved - {k})
            R = (y[:, None] - Xb @ W.T) ** 2
            z_new = np.argmin(R, axis=1)
            obj = float(R[np.arange(len(y)), z_new].mean())
            trace.objective.append(obj)
            trace.n_iter = it + 1
            small_gain = np.isfinite(prev) and abs(prev - obj) <= self.tol * max(prev, 1e-12)
            if np.array_equal(z_new, z) or small_gain:
                z = z_new
                trace.converged = True
                break
            prev, z = obj, z_new
        return W, z, trace

    def _fit_em(self, Xb, y, z0, rng):
        K, d, n = self.n_components, Xb.shape[1], len(y)
        R = np.full((n, K), 0.1 / max(K, 1))
        R[np.arange(n), z0] += 0.9
        R /= R.sum(1, keepdims=True)
        W = np.zeros((K, d))
        floor = 1e-4 * np.var(y) + 1e-9
        trace = FitTrace("em")
        prev = np.inf
        for it in range(self.max_iter):
            for k in range(K):
                if R[:, k].sum() < d:
                    W[k], idx = self._reseed(Xb, y, W, k, rng, skip=set())
                    R[idx] = 0.0
                    R[idx, k] = 1.0
                else:
                    W[k] = _ridge_fit(Xb, y, R[:, k], ridge=self.ridge)
            res = y[:, None] - Xb @ W.T
            Nk = R.sum(0) + 1e-12
            sig2 = np.maximum((R * res**2).sum(0) / Nk, floor)
            pi = Nk / Nk.sum()
            logp = -0.5 * np.log(2 * np.pi * sig2) - res**2 / (2 * sig2) + np.log(pi + 1e-12)
            ll = logsumexp(logp, axis=1)
            R = np.exp(logp - ll[:, None])
            obj = float(-ll.mean())  # negative log-likelihood per sample
            trace.objective.append(obj)
            trace.n_iter = it + 1
            if np.isfinite(prev) and abs(prev - obj) <= self.tol * max(abs(prev), 1e-12):
                trace.converged = True
                break
            prev = obj
        return W, np.argmax(R, axis=1), trace

    def _fit_gate(self, Xs, z, rng):
        self.gate_ = None
        self.constant_component_ = int(np.bincount(z, minlength=self.n_components).argmax())
        if self.n_components == 1 or len(np.unique(z)) < 2:
            return
        idx = np.arange(len(z))
        if len(idx) > self.max_svm_samples:
            idx = rng.choice(idx, size=self.max_svm_samples, replace=False)
        self.gate_ = SVC(kernel="rbf", C=self.svm_C, gamma=self.svm_gamma).fit(Xs[idx], z[idx])

    # -------------------------------------------------------------- predict
    def route(self, X) -> np.ndarray:
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        if self.gate_ is None:
            return np.full(Xs.shape[0], self.constant_component_, dtype=int)
        return self.gate_.predict(Xs).astype(int)

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Xb = _add_bias(self.scaler_.transform(X))
        z = self.route(X)
        return np.sum(Xb * self.W_[z], axis=1)

    def predict_oracle(self, X, y) -> np.ndarray:
        """Diagnostic upper bound: route every sample to its best regressor (needs y)."""
        Xb = _add_bias(self.scaler_.transform(np.asarray(X, dtype=float)))
        preds = Xb @ self.W_.T
        z = np.argmin(np.abs(preds - np.asarray(y)[:, None]), axis=1)
        return preds[np.arange(len(z)), z]

    def gate_accuracy(self, X, y) -> float:
        """How often the SVM picks the same regressor the oracle would."""
        Xb = _add_bias(self.scaler_.transform(np.asarray(X, dtype=float)))
        best = np.argmin(np.abs(Xb @ self.W_.T - np.asarray(y)[:, None]), axis=1)
        return float(np.mean(self.route(X) == best))
