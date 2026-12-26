"""Checks on whether the assumptions behind a fitted regression hold."""

import numpy as np
from scipy import stats

from ._checks import check_X
from .ols import LinearRegression


def vif(X):
    """Variance inflation factor per feature: 1 / (1 - R2) from regressing it on the others.

    A VIF of 10 means the coefficient's variance is 10 times what it would be
    if the feature were uncorrelated with the rest.
    """
    X = check_X(X)
    if X.shape[1] < 2:
        return np.ones(X.shape[1])
    others = (np.delete(X, j, axis=1) for j in range(X.shape[1]))
    return np.array([1 / (1 - LinearRegression().fit(o, X[:, j]).r2) for j, o in enumerate(others)])


def breusch_pagan(model, X):
    """Koenker's Breusch-Pagan test. A small p-value means the error variance depends on X.

    Returns (statistic, p-value).
    """
    lm = model.n * LinearRegression().fit(X, model.residuals**2).r2
    return lm, stats.chi2.sf(lm, model.k)


def jarque_bera(residuals):
    """Test of normality from skewness and kurtosis. Returns (statistic, p-value)."""
    r = np.asarray(residuals, dtype=float)
    z = (r - r.mean()) / r.std()
    jb = len(r) / 6 * (np.mean(z**3) ** 2 + (np.mean(z**4) - 3) ** 2 / 4)
    return jb, stats.chi2.sf(jb, 2)


def cooks_distance(model):
    """How far all fitted values move, in standardised units, when each row is dropped."""
    h = model.leverage
    return model.residuals**2 / ((model.k + 1) * model.sigma2) * h / (1 - h) ** 2
