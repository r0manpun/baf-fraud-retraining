"""Draw the monthly recall, false positive rate and fairness figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .protocol import METHODS, MODELS, TEST_MONTHS, VALIDATION_FPR_PERCENT

LABELS = {"logistic": "Logistic regression", "forest": "Random forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM"}
COLOURS = dict(static="#526578", expanding="#006C68", sliding="#AF410E")
MARKERS = dict(static="o", expanding="s", sliding="^")
LINES = dict(static="--", expanding="-", sliding="-.")


def charts(monthly, out):
    for metric, label, reference in [
        ("recall", "Fraud recall", None), ("ratio", "FPR ratio  (under 50 ÷ 50+)", 1),
        ("test_fpr", "Overall test false positive rate", VALIDATION_FPR_PERCENT / 100),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.5), sharex=True, sharey=True, layout="constrained")
        for model, ax in zip(MODELS, axes.flat):
            sub = monthly[monthly.model.eq(model)]
            if sub.empty:
                ax.set_title(f"{LABELS[model]} (pending)")
                ax.axis("off")
                continue
            for method in METHODS:
                means = sub[sub.method.eq(method)].groupby("month")[metric].mean()
                ax.plot(means.index, means.values, marker=MARKERS[method], ms=4.5, lw=1.8,
                        linestyle=LINES[method], label=method.title(), color=COLOURS[method])
            if reference is not None:
                ax.axhline(reference, lw=1, color="#737373", linestyle=":")
            ax.set_title(LABELS[model], loc="left", fontsize=11, fontweight="bold")
            ax.set_xticks(list(TEST_MONTHS))
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["right", "top"]].set_visible(False)
            if metric != "ratio":
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        indices = [i for i, model in enumerate(MODELS) if model in set(monthly.model)]
        axes.flat[indices[0]].legend(loc="best", frameon=False, fontsize=8)
        fig.suptitle(label, fontsize=15, fontweight="bold")
        fig.supxlabel("Test month")
        fig.savefig(out / f"{metric}.png", dpi=160)
        plt.close(fig)
