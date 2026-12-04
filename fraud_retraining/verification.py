"""Independently reconcile full reference CSVs against saved prediction flags."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .checkpoints import flags_for
from .data import TARGET, TIME, age_50_plus, load_audit_labels
from .metrics import METRICS, validation_fp_limit
from .protocol import BOOTSTRAP_DRAWS, METHODS, TEST_MONTHS, validation_month


def verify(data_path: Path, runs: Path, results: Path):
    monthly = pd.read_csv(results / "monthly_metrics.csv")
    summary = pd.read_csv(results / "summary.csv")
    paired = pd.read_csv(results / "paired_comparisons.csv")
    assert len(monthly) == 180 and len(summary) == 12 and len(paired) == 24
    assert len(monthly.drop_duplicates(["model", "seed", "train_months"])) == 108
    labels = load_audit_labels(data_path)
    assert len(labels) == 1_000_000 and labels[TARGET].sum() == 11_029
    assert monthly.validation_month.eq(monthly.month.map(validation_month)).all()
    assert monthly.validation_fp.le(validation_fp_limit(monthly.validation_genuine)).all()
    assert np.allclose(monthly.validation_fpr, monthly.validation_fp / monthly.validation_genuine)

    for (model, month), rows in monthly.groupby(["model", "month"]):
        rows = rows.set_index(["seed", "method"])
        seeds = sorted(rows.index.get_level_values("seed").unique())
        data = labels[labels[TIME].eq(month)]
        fraud = data[TARGET].eq(1).to_numpy()
        young = ~age_50_plus(data) & ~fraud
        old = ~(fraud | young)
        n_fraud, n_young, n_old = fraud.sum(), young.sum(), old.sum()
        flags = flags_for(runs / model, model, seeds, month, len(data)).astype(bool)
        for i, seed in enumerate(seeds):
            start = len(METHODS) * i
            seed_flags = flags[:, start:start + len(METHODS)]
            if month == TEST_MONTHS.start:
                assert (seed_flags == seed_flags[:, :1]).all()
            for j, method in enumerate(METHODS):
                flag = seed_flags[:, j]
                row = rows.loc[(seed, method)]
                tp, fp_young, fp_old = (int((flag & group).sum()) for group in (fraud, young, old))
                assert row.n == len(data)
                assert row.tp == tp and row.fn == n_fraud - tp
                assert row.fp_under50 == fp_young and row.fp_50plus == fp_old
                assert row.fp == fp_young + fp_old and row.tn == n_young + n_old - row.fp
                assert row.genuine_under50 == n_young and row.genuine_50plus == n_old
                young_rate, old_rate = fp_young / n_young, fp_old / n_old
                assert np.isclose(row.recall, tp / n_fraud)
                assert np.isclose(row.test_fpr, (fp_young + fp_old) / (n_young + n_old))
                assert np.isclose(row.fpr_under50, young_rate)
                assert np.isclose(row.fpr_50plus, old_rate)
                assert np.isclose(row.ratio, young_rate / old_rate)

    for metric in METRICS:
        assert summary[f"{metric}_valid_draws"].eq(BOOTSTRAP_DRAWS).all()
        key = ["model", "method"]
        expected = monthly.groupby(key)[metric].mean().sort_index()
        actual = summary.set_index(key)[metric].sort_index()
        assert np.allclose(actual, expected)
    assert paired.valid_draws.eq(BOOTSTRAP_DRAWS).all()
    expected_claim = paired.marginal_intervals_separate & ((paired.low > 0) | (paired.high < 0))
    assert paired.directional_claim.eq(expected_claim).all()

    print("Verified all 108 fitted-window records and all 180 expected monthly evaluations.")
    print("Recomputed confusion counts and age-group metrics directly from saved flags.")
    print("Verified identical month-3 flags, validation FPR caps, and aggregate means.")
    print("Verified all marginal and paired draws were valid and the directional rule was applied.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    verify(args.data, args.runs, args.out)
