"""Ridge and lasso.

Both standardise the features internally, so the penalty treats a feature in
kilograms and one in grams alike. Reported coefficients are in original units,
and the intercept is never penalised.
"""

import warnings

import numpy as np

from ._checks import check_X, check_Xy
from .validation import kfold


def _standardise(X, y):
    mean, std = X.mean(axis=0), X.std(axis=0)
    std = np.where(std > 0, std, 1.0)  # constant columns become zeros
    return (X - mean) / std, y - y.mean(), mean, std


class _Penalised:
    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {alpha}")
        self.alpha = alpha

    def _store(self, beta, y, mean, std):
        self.coef_std = beta
        self.coef = beta / std
        self.intercept = y.mean() - mean @ self.coef
        return self

    def predict(self, X):
        if not hasattr(self, "coef"):
            raise RuntimeError("call fit() first")
        return self.intercept + check_X(X, len(self.coef)) @ self.coef


class Ridge(_Penalised):
    """Minimise ||y - Zb||^2 + alpha * ||b||^2, where Z is standardised X."""

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        Z, yc, mean, std = _standardise(X, y)
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        keep = s > s[0] * max(Z.shape) * np.finfo(float).eps
        U, s, Vt = U[:, keep], s[keep], Vt[keep]
        # Each principal direction shrinks by s^2 / (s^2 + alpha): weak ones shrink most.
        return self._store(Vt.T @ (s / (s**2 + self.alpha) * (U.T @ yc)), y, mean, std)


class RidgeCV(Ridge):
    """Ridge with alpha chosen by leave-one-out error, computed from a single SVD."""

    def __init__(self, alphas=None):
        self.alphas = np.logspace(-3, 4, 71) if alphas is None else np.asarray(alphas, dtype=float)
        if np.any(self.alphas <= 0):
            raise ValueError("every alpha must be positive")

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        Z, yc, _, _ = _standardise(X, y)
        U, s, _ = np.linalg.svd(Z, full_matrices=False)
        shrink = s**2 / (s**2 + self.alphas[:, None])
        fitted = (shrink * (U.T @ yc)) @ U.T
        leverage = shrink @ (U**2).T + 1 / len(y)  # 1/n is the intercept's share
        self.cv_mse = np.mean(((yc - fitted) / (1 - leverage)) ** 2, axis=1)
        self.alpha = float(self.alphas[np.argmin(self.cv_mse)])
        return super().fit(X, y)


def _coordinate_descent(gram, Zy, alpha, beta, tol, max_iter):
    """Lasso by cyclic coordinate descent. gram = Z'Z/n and Zy = Z'y/n.

    A full sweep finds which coefficients are non-zero, cheaper sweeps settle
    just those, and the loop ends once a full sweep changes nothing.
    """
    beta = beta.copy()
    grad = Zy - gram @ beta
    diag = np.diag(gram).tolist()
    usable = np.flatnonzero(np.diag(gram) > 0).tolist()
    limit = tol * np.abs(Zy).max()
    full, columns = True, usable
    for _ in range(max_iter):
        biggest = 0.0
        for j in columns:
            old = float(beta[j])
            rho = float(grad[j]) + diag[j] * old
            size = abs(rho) - alpha  # soft threshold
            new = 0.0 if size <= 0 else (size if rho > 0 else -size) / diag[j]
            if new != old:
                beta[j] = new
                grad -= gram[j] * (new - old)
                biggest = max(biggest, abs(new - old))
        if biggest > limit:
            full, columns = False, np.flatnonzero(beta).tolist()
        elif full:
            return beta
        else:
            full, columns = True, usable
    warnings.warn(f"lasso stopped after {max_iter} sweeps", stacklevel=3)
    return beta


class Lasso(_Penalised):
    """Minimise ||y - Zb||^2 / (2n) + alpha * ||b||_1, where Z is standardised X."""

    def __init__(self, alpha=1.0, tol=1e-6, max_iter=10_000):
        super().__init__(alpha)
        self.tol, self.max_iter = tol, max_iter

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        Z, yc, mean, std = _standardise(X, y)
        n = len(y)
        beta = _coordinate_descent(Z.T @ Z / n, Z.T @ yc / n, self.alpha, np.zeros(Z.shape[1]), self.tol, self.max_iter)
        return self._store(beta, y, mean, std)


def lasso_path(X, y, alphas, tol=1e-6, max_iter=10_000):
    """Standardised coefficients for each alpha, shape (len(alphas), features).

    Pass alphas from large to small: each solution then warm-starts the next.
    """
    X, y = check_Xy(X, y)
    Z, yc, _, _ = _standardise(X, y)
    gram, Zy = Z.T @ Z / len(y), Z.T @ yc / len(y)
    beta, path = np.zeros(Z.shape[1]), []
    for alpha in alphas:
        beta = _coordinate_descent(gram, Zy, alpha, beta, tol, max_iter)
        path.append(beta)
    return np.array(path)


def alpha_grid(X, y, count=40, ratio=1e-3):
    """Log-spaced alphas from the smallest that zeroes every coefficient, downwards."""
    X, y = check_Xy(X, y)
    Z, yc, _, _ = _standardise(X, y)
    top = np.abs(Z.T @ yc).max() / len(y)
    if top == 0:
        raise ValueError("no feature is correlated with y")
    return np.geomspace(top, top * ratio, count)


class LassoCV(Lasso):
    """Lasso with alpha chosen by k-fold cross-validation.

    The grid runs from the largest useful alpha down to ``ratio`` times it.
    """

    def __init__(self, folds=5, count=40, ratio=1e-3, seed=0, tol=1e-4, max_iter=10_000):
        super().__init__(1.0, tol, max_iter)
        self.folds, self.count, self.ratio, self.seed = folds, count, ratio, seed

    def fit(self, X, y):
        X, y = check_Xy(X, y)
        self.alphas = alpha_grid(X, y, self.count, self.ratio)
        sse = np.zeros(self.count)
        for train, test in kfold(len(y), self.folds, self.seed):
            path = lasso_path(X[train], y[train], self.alphas, self.tol, self.max_iter)
            _, _, mean, std = _standardise(X[train], y[train])
            pred = y[train].mean() + ((X[test] - mean) / std) @ path.T
            sse += np.sum((y[test][:, None] - pred) ** 2, axis=0)
        self.cv_mse = sse / len(y)
        self.alpha = float(self.alphas[np.argmin(self.cv_mse)])
        if self.alpha == self.alphas[-1]:
            warnings.warn(
                "the best alpha is the smallest one tried: lower ratio, or use plain least squares", stacklevel=2
            )
        return super().fit(X, y)
