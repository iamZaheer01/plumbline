"""Linear regression built from the maths up, on NumPy and SciPy."""

from .diagnostics import breusch_pagan, cooks_distance, jarque_bera, vif
from .ols import LinearRegression
from .regularized import Lasso, LassoCV, Ridge, RidgeCV
from .solvers import solve_gd, solve_normal, solve_qr, solve_svd
from .validation import kfold, mae, r2_score, rmse

__version__ = "1.0.0"

__all__ = [
    "Lasso",
    "LassoCV",
    "LinearRegression",
    "Ridge",
    "RidgeCV",
    "breusch_pagan",
    "cooks_distance",
    "jarque_bera",
    "kfold",
    "mae",
    "r2_score",
    "rmse",
    "solve_gd",
    "solve_normal",
    "solve_qr",
    "solve_svd",
    "vif",
]
