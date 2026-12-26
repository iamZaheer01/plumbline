"""The figures. Each function draws one PNG."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": "#d0d0d0",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.axisbelow": True,
        "grid.color": "#ececec",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)


def solvers(digits, path):
    names = sorted(digits, key=digits.get)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh(names, [digits[n] for n in names], height=0.5, color=BLUE)
    for i, n in enumerate(names):
        ax.text(digits[n] + 0.15, i, f"{digits[n]:.1f}", va="center")
    ax.set(xlim=(0, 16), xlabel="Correct significant digits in the worst coefficient (double precision holds about 16)")
    ax.set_title("Same equation, different accuracy: NIST's Longley data")
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="x")
    _save(fig, path)


def coefficients(table, path):
    names = sorted(table, key=lambda n: abs(table[n]["per_sd"]))
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvline(0, color=MUTED, lw=1)
    for i, n in enumerate(names):
        c = table[n]
        clear = c["ci_low_per_sd"] > 0 or c["ci_high_per_sd"] < 0
        color = BLUE if clear else GREY
        ax.plot([c["ci_low_per_sd"], c["ci_high_per_sd"]], [i, i], color=color, lw=2, solid_capstyle="round")
        ax.plot(c["per_sd"], i, "o", color=color, ms=8, mec="white", mew=1.5)
    ax.plot([], [], "o-", color=BLUE, lw=2, label="95% interval excludes zero")
    ax.plot([], [], "o-", color=GREY, lw=2, label="Includes zero")
    ax.legend(frameon=False, loc="lower left")
    ax.set_yticks(range(len(names)), [f"{n}  (VIF {table[n]['vif']:.0f})" for n in names], color=INK)
    ax.set_xlabel("Change in progression score per 1 SD increase, other features held fixed")
    ax.set_title("Correlated blood lipids have the widest intervals")
    ax.grid(axis="x")
    _save(fig, path)


def lasso(alphas, path_coefs, chosen, names, path):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axhline(0, color="#d0d0d0", lw=1)
    lead = {"BMI": BLUE, "log triglycerides": ORANGE, "blood pressure": "#00b894"}
    for j, n in enumerate(names):
        ax.plot(
            alphas, path_coefs[:, j], color=lead.get(n, GREY), lw=2 if n in lead else 1.2, zorder=3 if n in lead else 2
        )
    for n, color in lead.items():
        ax.plot([], [], color=color, lw=2, label=n)
    ax.plot([], [], color=GREY, lw=1.2, label="other seven features")
    ax.set_ylim(-40, 52)
    ax.legend(frameon=False, loc="upper right", ncols=2)
    ax.axvline(chosen, ymax=0.82, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.annotate(
        "chosen by CV", (chosen, 0.02), xycoords=("data", "axes fraction"), xytext=(5, 0), textcoords="offset points"
    )
    ax.set(xlabel="Penalty strength (log scale)", ylabel="Coefficient per 1 SD")
    ax.set_title("BMI and triglycerides survive the strongest lasso penalty")
    ax.grid(axis="y")
    _save(fig, path)


def residuals(model, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    a.axhline(0, color=MUTED, lw=1)
    a.scatter(model.fitted, model.residuals, s=18, color=BLUE, alpha=0.55, lw=0)
    groups = np.array_split(np.argsort(model.fitted), 6)
    x = [model.fitted[g].mean() for g in groups]
    sd = np.array([model.residuals[g].std() for g in groups])
    a.plot(x, sd, color=ORANGE, lw=2, label="±1 SD of residuals, by sixth")
    a.plot(x, -sd, color=ORANGE, lw=2)
    a.legend(frameon=False, loc="lower left", fontsize=9)
    a.set(xlabel="Fitted value", ylabel="Residual", ylim=(-190, 190))
    a.set_title("Errors are smallest for low predictions")
    a.grid(axis="y")

    r = np.sort(model.residuals) / model.residuals.std()
    q = stats.norm.ppf((np.arange(1, len(r) + 1) - 0.5) / len(r))
    b.plot([-3.2, 3.2], [-3.2, 3.2], color=MUTED, lw=1)
    b.scatter(q, r, s=18, color=BLUE, alpha=0.55, lw=0)
    b.set(xlabel="Normal quantile", ylabel="Standardised residual")
    b.set_title("Their shape is close to normal")
    b.grid()
    fig.tight_layout(w_pad=3)
    _save(fig, path)


def predictions(y, pred, interval, path):
    order = np.argsort(pred)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    low, high = interval[order].T
    ax.fill_between(pred[order], low, high, color=BLUE, alpha=0.13, lw=0, label="95% prediction interval")
    ax.plot(pred[order], pred[order], color=BLUE, lw=2, label="Prediction")
    ax.scatter(pred, y, s=26, color=ORANGE, edgecolor="white", lw=0.8, zorder=3, label="Actual, unseen patients")
    ax.legend(frameon=False, loc="upper left")
    ax.set(xlabel="Predicted progression score", ylabel="Actual progression score")
    ax.set_title("Useful for ranking patients, too wide for one individual")
    ax.grid(axis="y")
    _save(fig, path)
