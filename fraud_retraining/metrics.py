"""Validation thresholds, fraud recall and age-group false positive rates."""

import numpy as np

from .protocol import VALIDATION_FPR_PERCENT

METRICS = ("recall", "test_fpr", "fpr_under50", "fpr_50plus", "ratio", "distance")


def validation_fp_limit(genuine_count):
    """Return the maximum number of genuine applications that may be flagged."""
    return genuine_count * VALIDATION_FPR_PERCENT // 100


def choose_threshold(scores, labels, rate=VALIDATION_FPR_PERCENT / 100):
    """Flag scores strictly above the boundary. Ties stay below the flag cutoff."""
    genuine = scores[labels == 0]
    if not len(genuine) or not np.isfinite(scores).all():
        raise ValueError("Validation needs genuine rows and finite scores")
    if rate == VALIDATION_FPR_PERCENT / 100:
        allowed = validation_fp_limit(len(genuine))
    else:
        allowed = int(len(genuine) * rate)
    index = len(genuine) - allowed - 1
    return float(np.partition(genuine, index)[index])


def measurements(labels, older, flags):
    """Return confusion counts and rates for one month of flagged applications."""
    fraud = labels == 1
    genuine = ~fraud
    young = genuine & ~older
    old = genuine & older
    n_fraud = int(fraud.sum())
    n_young, n_old = int(young.sum()), int(old.sum())
    n_genuine = n_young + n_old
    tp = int((fraud & flags).sum())
    fp_young, fp_old = int((young & flags).sum()), int((old & flags).sum())
    fp = fp_young + fp_old
    young_rate = fp_young / n_young if n_young else np.nan
    old_rate = fp_old / n_old if n_old else np.nan
    return dict(
        n=len(labels), fraud=n_fraud, genuine=n_genuine,
        tp=tp, fn=n_fraud - tp, fp=fp, tn=n_genuine - fp,
        genuine_under50=n_young, genuine_50plus=n_old,
        fp_under50=fp_young, fp_50plus=fp_old,
        recall=tp / n_fraud if n_fraud else np.nan,
        test_fpr=fp / n_genuine if n_genuine else np.nan,
        fpr_under50=young_rate, fpr_50plus=old_rate,
        ratio=young_rate / old_rate if old_rate > 0 else np.nan,
    )
