"""Four ways to minimise ||y - Xb||^2.

They agree on paper. In floating point they do not: forming X'X squares the
condition number of X, so the normal equations lose about twice as many digits
as QR or SVD on ill-conditioned data. See the Longley comparison in the README.
"""

import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular


def solve_normal(X, y):
    """Solve X'X b = X'y by Cholesky. Fast, but squares the condition number."""
    return cho_solve(cho_factor(X.T @ X), X.T @ y)


def solve_qr(X, y):
    """Factor X = QR, then back-substitute R b = Q'y. Never forms X'X."""
    Q, R = np.linalg.qr(X)
    check_full_rank(R, X.shape)
    return solve_triangular(R, Q.T @ y)


def solve_svd(X, y):
    """Minimum-norm solution via the SVD. The only solver here that handles rank deficiency."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    keep = s > s[0] * max(X.shape) * np.finfo(float).eps
    return Vt[keep].T @ ((U[:, keep].T @ y) / s[keep])


def solve_gd(X, y, tol=1e-10, max_iter=100_000):
    """Full-batch gradient descent with step 1/L, L being the largest curvature.

    The first column of X must be the intercept. The rest are standardised
    internally, because raw feature scales make plain gradient descent crawl.
    """
    if not np.all(X[:, 0] == 1):
        raise ValueError("solve_gd expects a leading column of ones")
    mean, std = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)
    if np.any(std == 0):
        raise np.linalg.LinAlgError("a feature is constant, so it duplicates the intercept")
    Z = (X[:, 1:] - mean) / std
    gram, Zy = Z.T @ Z / len(y), Z.T @ (y - y.mean()) / len(y)
    step = 1 / np.linalg.eigvalsh(gram)[-1]
    beta, scale = np.zeros(Z.shape[1]), max(np.abs(Zy).max(), np.finfo(float).tiny)
    for _ in range(max_iter):
        grad = gram @ beta - Zy
        if np.abs(grad).max() <= tol * scale:
            break
        beta -= step * grad
    else:
        warnings.warn(f"gradient descent stopped after {max_iter} iterations", stacklevel=2)
    coef = beta / std
    return np.concatenate([[y.mean() - mean @ coef], coef])


def check_full_rank(R, shape):
    """Raise if the triangular factor R shows linearly dependent columns.

    Columns are normalised first, so a feature measured in tiny units is not
    mistaken for a redundant one.
    """
    if shape[0] < shape[1]:
        raise np.linalg.LinAlgError(f"{shape[1]} coefficients cannot be fitted to {shape[0]} rows")
    norms = np.linalg.norm(R, axis=0)
    if np.any(norms == 0):
        raise np.linalg.LinAlgError("X has an all-zero column")
    s = np.linalg.svd(R / norms, compute_uv=False)
    if s[-1] <= s[0] * max(shape) * np.finfo(float).eps:
        raise np.linalg.LinAlgError("X is rank deficient: some columns are linear combinations of others")
