"""Ordinary least squares with full statistical inference."""

import numpy as np
from scipy import stats
from scipy.linalg import solve_triangular

from ._checks import check_X, check_Xy
from .solvers import check_full_rank


class LinearRegression:
    """Least-squares fit of y = b0 + Xb + error, solved by QR.

    ``cov`` picks the standard errors:

    * ``"classic"`` assumes every error has the same variance.
    * ``"HC3"`` stays valid when the variance changes from row to row.

    The coefficients are identical either way; only their uncertainty differs.
    In all inference arrays the intercept comes first.
    """

    def __init__(self, cov="classic"):
        if cov not in ("classic", "HC3"):
            raise ValueError(f"cov must be 'classic' or 'HC3', got {cov!r}")
        self.cov = cov

    def fit(self, X, y, names=None):
        X, y = check_Xy(X, y)
        n, k = X.shape
        if n <= k + 1:
            raise ValueError(f"need more than {k + 1} rows to fit {k} features and an intercept, got {n}")
        self.names = ["intercept", *(names if names is not None else [f"x{i + 1}" for i in range(k)])]
        if len(self.names) != k + 1:
            raise ValueError(f"got {len(self.names) - 1} names for {k} features")

        A = np.column_stack([np.ones(n), X])
        Q, R = np.linalg.qr(A)
        check_full_rank(R, A.shape)
        self.params = solve_triangular(R, Q.T @ y)
        self.intercept, self.coef = self.params[0], self.params[1:]

        self.fitted = A @ self.params
        self.residuals = y - self.fitted
        self.leverage = np.sum(Q**2, axis=1)  # diagonal of the hat matrix QQ'
        self.n, self.k, self.df_resid = n, k, n - k - 1

        rss = self.residuals @ self.residuals
        tss = np.sum((y - y.mean()) ** 2)
        self.sigma2 = rss / self.df_resid
        self.r2 = 1 - rss / tss if tss > 0 else np.nan
        self.adj_r2 = 1 - (1 - self.r2) * (n - 1) / self.df_resid
        with np.errstate(divide="ignore"):  # a perfect fit has infinite likelihood
            self.log_likelihood = -n / 2 * (np.log(2 * np.pi * rss / n) + 1)
            self.f_stat = np.divide(tss - rss, k * self.sigma2)
        self.aic = 2 * (k + 1) - 2 * self.log_likelihood
        self.bic = np.log(n) * (k + 1) - 2 * self.log_likelihood
        self.f_pvalue = stats.f.sf(self.f_stat, k, self.df_resid)

        R_inv = solve_triangular(R, np.eye(k + 1))
        self._xtx_inv = R_inv @ R_inv.T
        if self.cov == "classic":
            self.cov_params = self.sigma2 * self._xtx_inv
        else:
            # A row with leverage 1 is fitted exactly, so its error is unknowable.
            if np.any(self.leverage > 1 - 1e-10):
                raise ValueError("HC3 is undefined: at least one row has leverage 1")
            half = (R_inv @ Q.T) * (self.residuals / (1 - self.leverage))
            self.cov_params = half @ half.T
        self.std_err = np.sqrt(np.diag(self.cov_params))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.t = self.params / self.std_err
        self.pvalues = 2 * stats.t.sf(np.abs(self.t), self.df_resid)
        return self

    def predict(self, X):
        self._check_fitted()
        return self.intercept + check_X(X, self.k) @ self.coef

    def score(self, X, y):
        from .validation import r2_score

        return r2_score(y, self.predict(X))

    def conf_int(self, level=0.95):
        """Confidence interval for each parameter, shape (k + 1, 2)."""
        self._check_fitted()
        half = self._t_crit(level) * self.std_err
        return np.column_stack([self.params - half, self.params + half])

    def predict_interval(self, X, level=0.95, kind="prediction"):
        """Lower and upper bounds for each row, shape (rows, 2).

        ``kind="mean"`` bounds the average outcome at X. ``kind="prediction"``
        bounds a single new outcome, so it adds the noise variance and assumes
        that noise is normal with constant variance.
        """
        if kind not in ("mean", "prediction"):
            raise ValueError(f"kind must be 'mean' or 'prediction', got {kind!r}")
        centre = self.predict(X)
        A = np.column_stack([np.ones(len(centre)), X])
        var = np.sum((A @ self.cov_params) * A, axis=1)
        if kind == "prediction":
            var = var + self.sigma2
        half = self._t_crit(level) * np.sqrt(var)
        return np.column_stack([centre - half, centre + half])

    def summary(self, level=0.95):
        """Coefficient table as text."""
        ci = self.conf_int(level)
        width = max(map(len, self.names))
        lines = [
            f"n = {self.n}, R2 = {self.r2:.4f}, adjusted R2 = {self.adj_r2:.4f}, "
            f"F = {self.f_stat:.2f} (p = {self.f_pvalue:.3g})",
            f"standard errors: {self.cov}",
            "",
            f"{'':{width}} {'coef':>11} {'std err':>10} {'t':>8} {'p':>8} {'low':>11} {'high':>11}",
        ]
        for i, name in enumerate(self.names):
            lines.append(
                f"{name:{width}} {self.params[i]:11.4f} {self.std_err[i]:10.4f} {self.t[i]:8.2f} "
                f"{self.pvalues[i]:8.4f} {ci[i, 0]:11.4f} {ci[i, 1]:11.4f}"
            )
        return "\n".join(lines)

    def _t_crit(self, level):
        if not 0 < level < 1:
            raise ValueError(f"level must be between 0 and 1, got {level}")
        return stats.t.ppf((1 + level) / 2, self.df_resid)

    def _check_fitted(self):
        if not hasattr(self, "params"):
            raise RuntimeError("call fit() first")
