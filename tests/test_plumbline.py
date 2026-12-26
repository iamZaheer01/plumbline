"""Every result is checked against a source that shares no code with plumbline:
NIST certified values, statsmodels, scikit-learn, or a mathematical identity."""

import numpy as np
import pytest
import statsmodels.api as sm
from sklearn import linear_model, metrics
from sklearn.datasets import load_diabetes
from statsmodels.stats import diagnostic, outliers_influence, stattools

import plumbline as pb
from plumbline import longley
from plumbline.regularized import alpha_grid, lasso_path


@pytest.fixture(scope="module")
def data():
    return load_diabetes(return_X_y=True, scaled=False)


@pytest.fixture(scope="module")
def standardised(data):
    X, y = data
    return (X - X.mean(0)) / X.std(0), y


# --- NIST -------------------------------------------------------------------


def test_longley_data_matches_statsmodels_copy():
    d = sm.datasets.longley.load_pandas()
    np.testing.assert_allclose(longley.X, d.exog)
    np.testing.assert_allclose(longley.y, d.endog)


def test_ols_matches_nist_certified_values():
    m = pb.LinearRegression().fit(longley.X, longley.y)
    np.testing.assert_allclose(m.params, longley.CERTIFIED_PARAMS, rtol=1e-8)
    np.testing.assert_allclose(m.std_err, longley.CERTIFIED_STD_ERR, rtol=1e-8)
    assert m.r2 == pytest.approx(longley.CERTIFIED_R2, rel=1e-10)
    assert np.sqrt(m.sigma2) == pytest.approx(longley.CERTIFIED_RESIDUAL_SD, rel=1e-8)


def test_qr_and_svd_beat_normal_equations_on_longley():
    A = np.column_stack([np.ones(16), longley.X])
    digits = {f: longley.correct_digits(f(A, longley.y)) for f in (pb.solve_normal, pb.solve_qr, pb.solve_svd)}
    assert digits[pb.solve_qr] > digits[pb.solve_normal] + 2
    assert digits[pb.solve_svd] > digits[pb.solve_normal] + 2


# --- solvers ----------------------------------------------------------------


@pytest.mark.parametrize("solver", [pb.solve_normal, pb.solve_qr, pb.solve_svd, pb.solve_gd])
def test_solvers_agree_with_numpy(solver, data):
    X, y = data
    A = np.column_stack([np.ones(len(y)), X])
    np.testing.assert_allclose(solver(A, y), np.linalg.lstsq(A, y)[0], rtol=1e-5)


def test_gradient_descent_warns_when_it_runs_out_of_steps(data):
    X, y = data
    with pytest.warns(UserWarning, match="stopped after 3"):
        pb.solve_gd(np.column_stack([np.ones(len(y)), X]), y, max_iter=3)


def test_svd_gives_minimum_norm_solution_when_rank_deficient():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3))
    X = np.column_stack([X, X[:, 0] + X[:, 1]])
    y = rng.normal(size=30)
    np.testing.assert_allclose(pb.solve_svd(X, y), np.linalg.pinv(X) @ y, atol=1e-10)
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        pb.solve_qr(X, y)


# --- OLS inference ----------------------------------------------------------


@pytest.mark.parametrize("cov", ["classic", "HC3"])
def test_inference_matches_statsmodels(cov, data):
    X, y = data
    m = pb.LinearRegression(cov).fit(X, y)
    ref = sm.OLS(y, sm.add_constant(X)).fit()
    robust = ref if cov == "classic" else ref.get_robustcov_results("HC3", use_t=True)
    np.testing.assert_allclose(m.params, robust.params, rtol=1e-8)
    np.testing.assert_allclose(m.std_err, robust.bse, rtol=1e-8)
    np.testing.assert_allclose(m.pvalues, robust.pvalues, rtol=1e-6)
    np.testing.assert_allclose(m.conf_int(0.9), robust.conf_int(0.1), rtol=1e-7)
    for ours, theirs in [
        (m.r2, ref.rsquared),
        (m.adj_r2, ref.rsquared_adj),
        (m.f_stat, ref.fvalue),
        (m.f_pvalue, ref.f_pvalue),
        (m.aic, ref.aic),
        (m.bic, ref.bic),
    ]:
        assert ours == pytest.approx(theirs, rel=1e-8)


def test_intervals_match_statsmodels(data):
    X, y = data
    m = pb.LinearRegression().fit(X[50:], y[50:])
    ref = sm.OLS(y[50:], sm.add_constant(X[50:])).fit().get_prediction(sm.add_constant(X[:50]))
    np.testing.assert_allclose(m.predict_interval(X[:50]), ref.conf_int(obs=True), rtol=1e-8)
    np.testing.assert_allclose(m.predict_interval(X[:50], kind="mean"), ref.conf_int(), rtol=1e-8)


def test_confidence_intervals_cover_the_truth_95_percent_of_the_time():
    rng = np.random.default_rng(1)
    X, beta = rng.normal(size=(40, 2)), np.array([2.0, -1.0])
    hits = 0
    for _ in range(2000):
        ci = pb.LinearRegression().fit(X, 3 + X @ beta + rng.normal(size=40)).conf_int()[1]
        hits += ci[0] <= 2.0 <= ci[1]
    assert hits / 2000 == pytest.approx(0.95, abs=0.02)


def test_residuals_are_orthogonal_to_features(data):
    X, y = data
    m = pb.LinearRegression().fit(X, y)
    assert abs(m.residuals.sum()) < 1e-7
    np.testing.assert_allclose(X.T @ m.residuals, 0, atol=1e-5)
    assert m.leverage.sum() == pytest.approx(m.k + 1)


def test_changing_units_does_not_change_predictions(data):
    X, y = data
    scale = np.geomspace(1e-6, 1e6, X.shape[1])
    a = pb.LinearRegression().fit(X, y)
    b = pb.LinearRegression().fit(X * scale, y)
    np.testing.assert_allclose(a.predict(X), b.predict(X * scale), rtol=1e-7)
    np.testing.assert_allclose(a.t[1:], b.t[1:], rtol=1e-6)


# --- diagnostics ------------------------------------------------------------


def test_diagnostics_match_statsmodels(data):
    X, y = data
    A = sm.add_constant(X)
    m, ref = pb.LinearRegression().fit(X, y), sm.OLS(y, A).fit()
    expected_vif = [outliers_influence.variance_inflation_factor(A, j) for j in range(1, A.shape[1])]
    np.testing.assert_allclose(pb.vif(X), expected_vif, rtol=1e-7)
    np.testing.assert_allclose(pb.breusch_pagan(m, X), diagnostic.het_breuschpagan(ref.resid, A)[:2], rtol=1e-7)
    np.testing.assert_allclose(pb.jarque_bera(m.residuals), stattools.jarque_bera(ref.resid)[:2], rtol=1e-7)
    np.testing.assert_allclose(pb.cooks_distance(m), ref.get_influence().cooks_distance[0], rtol=1e-6)


# --- ridge and lasso --------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.1, 10, 1000])
def test_ridge_matches_sklearn(alpha, standardised, data):
    ref = linear_model.Ridge(alpha=alpha).fit(*standardised)
    m = pb.Ridge(alpha).fit(*data)
    np.testing.assert_allclose(m.coef_std, ref.coef_, rtol=1e-7)
    np.testing.assert_allclose(m.predict(data[0]), ref.predict(standardised[0]), rtol=1e-8)


@pytest.mark.parametrize("alpha", [0.05, 1, 10])
def test_lasso_matches_sklearn(alpha, standardised, data):
    ref = linear_model.Lasso(alpha=alpha, tol=1e-12, max_iter=200_000).fit(*standardised)
    m = pb.Lasso(alpha, tol=1e-10, max_iter=200_000).fit(*data)
    np.testing.assert_allclose(m.coef_std, ref.coef_, atol=1e-5)


def test_zero_penalty_recovers_ols(data):
    np.testing.assert_allclose(pb.Ridge(0).fit(*data).coef, pb.LinearRegression().fit(*data).coef, rtol=1e-8)


def test_lasso_grid_starts_where_every_coefficient_is_zero(data):
    alphas = alpha_grid(*data)
    path = lasso_path(*data, alphas)
    np.testing.assert_allclose(path[0], 0, atol=1e-9)
    assert np.count_nonzero(path[1]) >= 1


def test_ridge_leave_one_out_shortcut_equals_brute_force(data):
    # The shortcut keeps the standardisation fixed, so brute force must as well.
    X, y = data[0][:40], data[1][:40]
    Z, alpha = (X - X.mean(0)) / X.std(0), 5.0
    A = np.column_stack([np.ones(40), Z])
    penalty = np.diag([0.0] + [alpha] * Z.shape[1])
    errors = []
    for i in range(40):
        keep = np.arange(40) != i
        b = np.linalg.solve(A[keep].T @ A[keep] + penalty, A[keep].T @ y[keep])
        errors.append((y[i] - A[i] @ b) ** 2)
    assert pb.RidgeCV([alpha]).fit(X, y).cv_mse[0] == pytest.approx(np.mean(errors), rel=1e-8)


def test_lasso_cv_finds_the_real_features():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 20))
    y = 5 * X[:, 3] - 4 * X[:, 7] + rng.normal(size=200)
    m = pb.LassoCV().fit(X, y)
    assert set(np.argsort(-np.abs(m.coef_std))[:2]) == {3, 7}
    assert m.alphas[-1] < m.alpha < m.alphas[0]


# --- validation and bad input -----------------------------------------------


def test_kfold_tests_every_row_exactly_once():
    seen = []
    for train, test in pb.kfold(23, 5):
        assert not set(train) & set(test)
        assert len(train) + len(test) == 23
        seen.extend(test)
    assert sorted(seen) == list(range(23))


def test_metrics_match_sklearn(data):
    X, y = data
    m = pb.LinearRegression().fit(X, y)
    pred = m.predict(X)
    assert pb.rmse(y, pred) == pytest.approx(metrics.root_mean_squared_error(y, pred))
    assert pb.mae(y, pred) == pytest.approx(metrics.mean_absolute_error(y, pred))
    assert m.score(X, y) == pytest.approx(metrics.r2_score(y, pred)) == pytest.approx(m.r2)


def test_bad_input_is_rejected_with_a_clear_message():
    X, y = np.random.default_rng(0).normal(size=(10, 2)), np.arange(10.0)
    ols = pb.LinearRegression
    bad = np.where(np.arange(20).reshape(10, 2) == 3, np.nan, X)
    cases = [
        (lambda: ols().fit(bad, y), "NaN"),
        (lambda: ols().fit(X[:, 0], y), "2-D"),
        (lambda: ols().fit(X, y[:5]), "rows"),
        (lambda: ols().fit(X[:3], y[:3]), "need more than"),
        (lambda: ols().fit(X, y).predict(X[:, :1]), "features"),
        (lambda: ols().fit(X, y).conf_int(95), "between 0 and 1"),
        (lambda: ols("robust"), "cov must be"),
        (lambda: pb.Lasso(-1), "non-negative"),
    ]
    for call, message in cases:
        with pytest.raises(ValueError, match=message):
            call()
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        ols().fit(np.column_stack([X, X[:, 0] * 2]), y)
    with pytest.raises(RuntimeError, match="fit"):
        ols().predict(X)


def test_summary_lists_every_feature(data):
    text = pb.LinearRegression("HC3").fit(*data, names=list("abcdefghij")).summary()
    assert "HC3" in text
    assert len(text.splitlines()) == 4 + 11
