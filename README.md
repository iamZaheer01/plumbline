# Plumbline

**Linear regression from scratch, held against the truth.**

[![CI](https://github.com/iamZaheer01/plumbline/actions/workflows/ci.yml/badge.svg)](https://github.com/iamZaheer01/plumbline/actions/workflows/ci.yml)

A plumb line is the weighted string builders use to check that something is truly straight. This one fits straight lines: linear regression written from the maths up in Python, checked against certified answers from NIST (the US standards institute), then used to predict how diabetes progresses in 442 real patients.

The `plumbline` package needs only NumPy and SciPy. It covers least squares with standard errors, p-values and intervals, plus ridge, lasso and tests of the model's assumptions. scikit-learn and statsmodels appear only in the tests and analysis, as independent references and data sources.

## What I found

**1. The textbook formula loses digits.** Solving `(XᵀX)b = Xᵀy` directly is how linear regression is usually taught. On NIST's Longley data, whose features are highly correlated, it gets 7 digits right. QR gets 11 from the same data, so `plumbline` uses QR. Gradient descent was still short of the answer after 100,000 steps.

![Correct digits by solver](images/solvers.png)

**2. Plain linear regression was enough.** Ridge and lasso did not meaningfully beat it. Adding squares and interactions made it clearly worse, and lasso repaired most of that damage.

| Model | Cross-validated RMSE | Test RMSE | Test R² |
|---|---|---|---|
| Predict the mean | 77.7 | 74.9 | -0.02 |
| OLS, BMI only | 62.1 | 63.5 | 0.27 |
| **OLS, 10 features** | **53.9** | **57.1** | **0.41** |
| Ridge | 54.1 | 57.0 | 0.41 |
| Lasso | 54.0 | 56.9 | 0.41 |
| OLS, 64 features | 59.2 | 64.7 | 0.24 |
| Lasso, 64 features | 54.3 | 59.6 | 0.36 |

RMSE is in points of the progression score, which has a standard deviation of 77. Cross-validation is 10-fold, repeated 5 times on 332 patients. The other 110 were held out for the test columns.

**3. "Not significant" did not mean "not related".** In the full model HDL cholesterol looks irrelevant (p = 0.63). The five blood lipid measurements overlap so heavily that the model cannot separate their effects: total cholesterol has a variance inflation factor of 59. After dropping total cholesterol and the cholesterol/HDL ratio, every factor is below 2 and HDL has a clear negative association (p < 0.0001), while adjusted R² barely moves (0.507 to 0.504).

![Coefficients with confidence intervals](images/coefficients.png)

**4. The error bars are right on average, but not for everyone.** Across 500 random splits, 95% prediction intervals contained 95.8% of unseen outcomes. That hides a pattern: coverage was 98% for the third of patients with the lowest predictions and 93% for the highest third. The Breusch-Pagan test agrees that the error size varies (p = 0.004), so the coefficient intervals above use HC3 standard errors, which allow for it.

![Residual diagnostics](images/residuals.png)

![Predictions on unseen patients](images/predictions.png)

The intervals span about 213 points, so the model can help rank patients by risk but cannot forecast one person's outcome.

![Lasso path](images/lasso_path.png)

## Use it

```bash
git clone https://github.com/iamZaheer01/plumbline.git
cd plumbline
pip install -e ".[dev]"

pytest                   # run the tests
python analysis/run.py   # rebuild every number and figure above
```

```python
import numpy as np
from plumbline import LinearRegression

rng = np.random.default_rng(0)
X = rng.normal(size=(100, 2))
y = 3 + 2 * X[:, 0] - X[:, 1] + rng.normal(size=100)

model = LinearRegression(cov="HC3").fit(X, y, names=["a", "b"])
print(model.summary())
model.predict_interval(X[:5])  # 95% range for each new outcome
```

## How it is checked

| What | Checked against |
|---|---|
| Coefficients, standard errors, R² | NIST certified values, to 8 or more digits |
| p-values, intervals, AIC, BIC, HC3, all diagnostics | statsmodels |
| Ridge, lasso, metrics | scikit-learn |
| 95% confidence intervals | 2,000 simulated datasets with a known answer |
| Ridge's leave-one-out shortcut | Actually leaving out each row |

## Files

- `plumbline/solvers.py`: normal equations, QR, SVD and gradient descent
- `plumbline/ols.py`: least squares and its inference
- `plumbline/regularized.py`: ridge (by SVD) and lasso (by coordinate descent), with cross-validation
- `plumbline/diagnostics.py`: VIF, Breusch-Pagan, Jarque-Bera and Cook's distance
- `analysis/run.py`: the diabetes study; every result is saved in `analysis/results.json`
- `tests/`: the checks listed above

## Limitations

- These are associations, not causes. Nothing here says that changing a patient's HDL would change their outcome.
- The choice to drop two lipid measurements was made after seeing the full model, so the HDL p-value is optimistic and needs confirming on new patients.
- One test set of 110 patients is small. Gaps of a point or so between models are noise.
- The prediction intervals assume equal error for every patient, which finding 4 shows is only roughly true.
- The dataset does not say which sex is coded 1 or 2, so that coefficient's direction cannot be interpreted. Its notes describe the triglycerides column only as "possibly" the log of serum triglycerides.
- This is a learning project, not a medical tool.

## Data

- **Diabetes:** Efron, Hastie, Johnstone and Tibshirani (2004), *Least Angle Regression*, as bundled with scikit-learn. Ten measurements at baseline, and a progression score one year later.
- **Longley:** [NIST Statistical Reference Datasets](https://www.itl.nist.gov/div898/strd/lls/data/Longley.shtml).

## License

MIT
