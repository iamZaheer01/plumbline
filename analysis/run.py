"""Predict diabetes progression and test how far the model can be trusted.

Writes analysis/results.json and every figure in images/. Takes about 20 seconds on a laptop.
Run from the project root: python analysis/run.py
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # small matrices: threads only add overhead

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import figures
import numpy as np
from sklearn.datasets import load_diabetes

import plumbline as pb
from plumbline import longley
from plumbline.regularized import alpha_grid, lasso_path

ROOT = Path(__file__).resolve().parent.parent
NAMES = [
    "age",
    "sex",
    "BMI",
    "blood pressure",
    "total cholesterol",
    "LDL",
    "HDL",
    "cholesterol/HDL",
    "log triglycerides",
    "glucose",
]
SEED = 42


class Mean:
    """The baseline: predict the average for everyone."""

    def fit(self, X, y):
        self.mean = y.mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.mean)


class OnColumns:
    """Fit a model on a subset of columns."""

    def __init__(self, model, columns):
        self.model, self.columns = model, columns

    def fit(self, X, y):
        self.model.fit(X[:, self.columns], y)
        return self

    def predict(self, X):
        return self.model.predict(X[:, self.columns])


class Quadratic:
    """Fit a model on features plus their squares and pairwise products."""

    def __init__(self, model):
        self.model = model

    def _expand(self, X):
        Z = (X - self.mean) / self.std
        # A two-valued column's square adds nothing beyond the column itself.
        pairs = [(i, j) for i in range(Z.shape[1]) for j in range(i, Z.shape[1]) if i != j or not self.binary[i]]
        return np.column_stack([Z, *(Z[:, i] * Z[:, j] for i, j in pairs)])

    def fit(self, X, y):
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)
        self.binary = [len(np.unique(c)) <= 2 for c in X.T]
        self.model.fit(self._expand(X), y)
        return self

    def predict(self, X):
        return self.model.predict(self._expand(X))


MODELS = {
    "Mean only": Mean,
    "OLS, BMI only": lambda: OnColumns(pb.LinearRegression(), [2]),
    "OLS, 10 features": pb.LinearRegression,
    "Ridge": pb.RidgeCV,
    "Lasso": lambda: pb.LassoCV(ratio=1e-4),
    "OLS, 64 features": lambda: Quadratic(pb.LinearRegression()),
    "Lasso, 64 features": lambda: Quadratic(pb.LassoCV(count=30, ratio=1e-2)),
}


def score_fold(job):
    X, y, train, test = job
    # On some folds the 10-feature lasso wants no penalty at all, which is a finding, not a fault.
    warnings.filterwarnings("ignore", message="the best alpha is the smallest")
    return {name: pb.rmse(y[test], make().fit(X[train], y[train]).predict(X[test])) for name, make in MODELS.items()}


def compare_models(X, y, train, test, pool):
    """Repeated 10-fold CV on the training rows, then one look at the test rows."""
    Xt, yt = X[train], y[train]
    folds = [(Xt, yt, a, b) for repeat in range(5) for a, b in pb.kfold(len(yt), 10, seed=repeat)]
    scores = list(pool.map(score_fold, folds, chunksize=5))
    out = {}
    for name, make in MODELS.items():
        fold_rmse = np.array([s[name] for s in scores])
        gap = fold_rmse - np.array([s["OLS, 10 features"] for s in scores])
        pred = make().fit(Xt, yt).predict(X[test])
        out[name] = {
            "cv_rmse": fold_rmse.mean(),
            "cv_gap_to_ols": gap.mean(),
            "test_rmse": pb.rmse(y[test], pred),
            "test_mae": pb.mae(y[test], pred),
            "test_r2": pb.r2_score(y[test], pred),
        }
    return out


def compare_solvers():
    A = np.column_stack([np.ones(len(longley.y)), longley.X])
    out = {"condition_number": np.linalg.cond(A), "digits": {}}
    for label, solver in {
        "Normal equations": pb.solve_normal,
        "Gradient descent": pb.solve_gd,
        "QR": pb.solve_qr,
        "SVD": pb.solve_svd,
    }.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out["digits"][label] = longley.correct_digits(solver(A, longley.y))
        if caught:
            out.setdefault("did_not_converge", []).append(label)
    return out


def interval_coverage(X, y, splits=500):
    """How often 95% prediction intervals contain unseen outcomes, over random splits."""
    rng = np.random.default_rng(SEED)
    hit, pred = [], []
    for _ in range(splits):
        order = rng.permutation(len(y))
        test, train = order[:110], order[110:]
        m = pb.LinearRegression().fit(X[train], y[train])
        low, high = m.predict_interval(X[test]).T
        hit.append((low <= y[test]) & (y[test] <= high))
        pred.append(m.predict(X[test]))
    hit, pred = np.concatenate(hit), np.concatenate(pred)
    cuts = np.quantile(pred, [1 / 3, 2 / 3])
    third = np.digitize(pred, cuts)
    return {"overall": hit.mean(), "by_predicted_third": [hit[third == i].mean() for i in range(3)]}


def bootstrap(X, y, draws=2000):
    """Refit on resampled patients to see how much each coefficient moves."""
    rng = np.random.default_rng(SEED)
    rows = (rng.integers(0, len(y), len(y)) for _ in range(draws))
    return np.array([pb.LinearRegression().fit(X[r], y[r]).coef for r in rows])


def main():
    X, y = load_diabetes(return_X_y=True, scaled=False)
    order = np.random.default_rng(SEED).permutation(len(y))
    test, train = order[:110], order[110:]

    solvers = compare_solvers()
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 1)) as pool:
        models = compare_models(X, y, train, test, pool)

    # Inference uses all rows: the aim here is to describe, not to score.
    std = X.std(axis=0)
    classic = pb.LinearRegression().fit(X, y, NAMES)
    robust = pb.LinearRegression("HC3").fit(X, y, NAMES)
    boot = bootstrap(X, y)
    vifs = pb.vif(X)
    ci = robust.conf_int()[1:]
    bp, jb, cook = pb.breusch_pagan(classic, X), pb.jarque_bera(classic.residuals), pb.cooks_distance(classic)
    lipids = [4, 5, 6, 7, 8]
    reduced = [i for i in range(10) if i not in (4, 7)]
    reduced_fit = pb.LinearRegression("HC3").fit(X[:, reduced], y, [NAMES[i] for i in reduced])

    results = {
        "rows": len(y),
        "train_rows": len(train),
        "test_rows": len(test),
        "target_mean": y.mean(),
        "target_sd": y.std(ddof=1),
        "solvers": solvers,
        "models": models,
        "fit": {"r2": classic.r2, "adj_r2": classic.adj_r2, "f_pvalue": classic.f_pvalue, "aic": classic.aic},
        "coefficients": {
            name: {
                "per_unit": classic.coef[i],
                "per_sd": classic.coef[i] * std[i],
                "sd": std[i],
                "ci_low_per_sd": ci[i, 0] * std[i],
                "ci_high_per_sd": ci[i, 1] * std[i],
                "p_classic": classic.pvalues[i + 1],
                "p_hc3": robust.pvalues[i + 1],
                "vif": vifs[i],
                "bootstrap_share_positive": np.mean(boot[:, i] > 0),
            }
            for i, name in enumerate(NAMES)
        },
        "without_two_redundant_lipids": {
            "adj_r2": reduced_fit.adj_r2,
            "aic": reduced_fit.aic,
            "vif": dict(zip(reduced_fit.names[1:], pb.vif(X[:, reduced]), strict=True)),
            "per_sd": dict(zip(reduced_fit.names[1:], reduced_fit.coef * std[reduced], strict=True)),
            "p_hc3": dict(zip(reduced_fit.names[1:], reduced_fit.pvalues[1:], strict=True)),
        },
        "lipid_correlations": np.corrcoef(X[:, lipids].T).round(3),
        "diagnostics": {
            "breusch_pagan_p": bp[1],
            "jarque_bera_p": jb[1],
            "max_cooks_distance": cook.max(),
            "max_leverage": classic.leverage.max(),
        },
        "interval_coverage": interval_coverage(X, y),
    }
    text = json.dumps(results, indent=2, default=lambda v: v.tolist())
    (ROOT / "analysis" / "results.json").write_text(text + "\n", encoding="utf-8", newline="\n")

    out = ROOT / "images"
    out.mkdir(exist_ok=True)
    figures.solvers(solvers["digits"], out / "solvers.png")
    figures.coefficients(results["coefficients"], out / "coefficients.png")
    alphas = alpha_grid(X, y, 120, 1e-4)
    figures.lasso(alphas, lasso_path(X, y, alphas), pb.LassoCV().fit(X, y).alpha, NAMES, out / "lasso_path.png")
    figures.residuals(classic, out / "residuals.png")
    m = pb.LinearRegression().fit(X[train], y[train])
    figures.predictions(y[test], m.predict(X[test]), m.predict_interval(X[test]), out / "predictions.png")

    print(robust.summary(), "\n")
    for name, s in models.items():
        print(f"{name:20} CV RMSE {s['cv_rmse']:6.2f}   test RMSE {s['test_rmse']:6.2f}   test R2 {s['test_r2']:.3f}")


if __name__ == "__main__":
    main()
