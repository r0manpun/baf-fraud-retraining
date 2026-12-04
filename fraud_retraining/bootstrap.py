"""Summarise monthly results and compute paired, stratified bootstrap intervals."""

from itertools import combinations

import numpy as np

from .checkpoints import flags_for
from .data import TARGET, TIME, age_50_plus
from .metrics import METRICS
from .protocol import BOOTSTRAP_SEED, METHODS, TEST_MONTHS


def stratum_rates(patterns, lookup, draws, rng):
    """Exact row-bootstrap equivalent using joint binary flag pattern counts."""
    if not len(patterns):
        raise ValueError("Each audited month needs fraud and genuine cases from both age groups")
    counts = np.bincount(patterns, minlength=len(lookup))
    present = counts > 0
    weights = counts[present] / len(patterns)
    boot_counts = rng.multinomial(len(patterns), weights, size=draws)
    return (boot_counts @ lookup[present]) / len(patterns)


def bootstrap(directory, model, seeds, labels, draws):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bits = np.arange(len(seeds) * len(METHODS))
    lookup = (np.arange(2 ** len(bits))[:, None] >> bits) & 1
    weights = 2 ** bits
    rates = []
    for month in TEST_MONTHS:
        data = labels[labels[TIME].eq(month)]
        fraud = data[TARGET].eq(1).to_numpy()
        older = age_50_plus(data)
        flags = flags_for(directory, model, seeds, month, len(data))
        patterns = flags @ weights
        young_stratum = ~fraud & ~older
        old_stratum = ~fraud & older
        recall = stratum_rates(patterns[fraud], lookup, draws, rng)
        young = stratum_rates(patterns[young_stratum], lookup, draws, rng)
        old = stratum_rates(patterns[old_stratum], lookup, draws, rng)
        fpr = (young * young_stratum.sum() + old * old_stratum.sum()) / (~fraud).sum()
        ratio = np.divide(young, old, out=np.full_like(young, np.nan), where=old > 0)
        rates.append(np.stack((recall, fpr, young, old, ratio, np.abs(ratio - 1)), axis=2))
    # Draws remain paired across methods. All five months and all seeds get equal weight.
    shape = (len(TEST_MONTHS), draws, len(seeds), len(METHODS), len(METRICS))
    return np.stack(rates).reshape(shape).mean(axis=(0, 2))


def interval(values):
    finite = values[np.isfinite(values)]
    if len(finite) < 0.95 * len(values):
        return np.nan, np.nan, len(finite)
    low, high = np.quantile(finite, [0.025, 0.975])
    return low, high, len(finite)


def summarise(monthly, draws):
    means = monthly.groupby("method")[list(METRICS)].mean()
    rows, pairs = [], []
    bounds = {}
    model = monthly["model"].iloc[0]
    for i, method in enumerate(METHODS):
        row = dict(model=model, method=method)
        for j, metric in enumerate(METRICS):
            low, high, valid = interval(draws[:, i, j])
            bounds[method, metric] = (low, high)
            row.update({metric: means.loc[method, metric], f"{metric}_low": low,
                        f"{metric}_high": high, f"{metric}_valid_draws": valid})
        rows.append(row)
    for i, j in combinations(range(len(METHODS)), 2):
        a, b = METHODS[i], METHODS[j]
        for metric in ("recall", "distance"):
            k = METRICS.index(metric)
            low, high, valid = interval(draws[:, j, k] - draws[:, i, k])
            a_low, a_high = bounds[a, metric]
            b_low, b_high = bounds[b, metric]
            separate = a_high < b_low or b_high < a_low
            # The specification requires withholding a directional claim when marginal CIs overlap.
            claim = bool(separate and (low > 0 or high < 0))
            pairs.append(dict(model=model, first=a, second=b, metric=metric,
                              second_minus_first=means.loc[b, metric] - means.loc[a, metric],
                              low=low, high=high, valid_draws=valid,
                              marginal_intervals_separate=separate, directional_claim=claim))
    return rows, pairs
