"""Matched static LightGBM age-feature ablation using the existing BAF protocol."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

from fraud_retraining.data import (AGE, TIME, BASE_V2_SHA256, MonthData,
                                   dataset_fingerprint, load_months)
from fraud_retraining.models import make_model, make_preprocessor
from fraud_retraining.training import score_months, evaluate_window
from fraud_retraining.metrics import choose_threshold, METRICS
from fraud_retraining.protocol import (DEFAULT_SEEDS, TEST_MONTHS, DATA_MONTHS,
                                      BOOTSTRAP_DRAWS, BOOTSTRAP_SEED,
                                      validation_month)
from fraud_retraining.bootstrap import stratum_rates, interval


def include_age(months, path):
    """Restore age in original row order without changing the audit groups."""
    ages = pd.read_csv(path, usecols=[TIME, AGE])
    return [MonthData(batch.features.assign(**{
        AGE: ages.loc[ages[TIME].eq(month), AGE].to_numpy()}),
        batch.labels, batch.age_50_plus)
        for month, batch in zip(DATA_MONTHS, months)]


def paired_intervals(months, flags, seeds, draws):
    """Resample identical test rows for both variants and all seeds."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bits = np.arange(2 * len(seeds))
    lookup = (np.arange(2 ** len(bits))[:, None] >> bits) & 1
    rates = []
    for month in TEST_MONTHS:
        batch = months[month]
        fraud = batch.labels == 1
        young = ~fraud & ~batch.age_50_plus
        older = ~fraud & batch.age_50_plus
        matrix = np.column_stack([flags[month, seed, included]
                                  for seed in seeds for included in (True, False)])
        patterns = matrix @ (2 ** bits)
        recall = stratum_rates(patterns[fraud], lookup, draws, rng)
        y = stratum_rates(patterns[young], lookup, draws, rng)
        o = stratum_rates(patterns[older], lookup, draws, rng)
        fpr = (y * young.sum() + o * older.sum()) / (~fraud).sum()
        ratio = np.divide(y, o, out=np.full_like(y, np.nan), where=o > 0)
        rates.append(np.stack((recall, fpr, y, o, ratio, abs(ratio - 1)), axis=-1)
                     .reshape(draws, len(seeds), 2, len(METRICS)))
    averaged = np.stack(rates).mean(axis=(0, 2))
    return averaged[:, 1, :] - averaged[:, 0, :]


def run(path, out, seeds, threads, draws, demo=False):
    fingerprint = dataset_fingerprint(path)
    if not demo and fingerprint != BASE_V2_SHA256:
        raise ValueError('Expected official unmodified BAF Base.csv v2')
    months, numerical = load_months(path, demo)
    with_age = include_age(months, path)
    targets = [(month, 'static') for month in TEST_MONTHS]
    rows, flags = [], {}
    for seed in seeds:
        for included in (True, False):
            batches = with_age if included else months
            columns = numerical + [AGE] if included else numerical
            estimator = make_model('lightgbm', seed, threads, 100)
            preprocessor = make_preprocessor('lightgbm', columns)
            scores, n, seconds = score_months(estimator, preprocessor, batches, (0, 1), targets)
            records, _ = evaluate_window('lightgbm', seed, (0, 1), targets,
                                         batches, scores, n, seconds)
            for record in records:
                record['age_feature'] = included
                rows.append(record)
            for month in TEST_MONTHS:
                val = validation_month(month)
                threshold = choose_threshold(scores[val], batches[val].labels)
                flags[month, seed, included] = scores[month] > threshold
            print(f'LightGBM seed={seed}, age_feature={included}: {seconds:.1f}s', flush=True)
    monthly = pd.DataFrame(rows)
    monthly['distance'] = abs(monthly['ratio'] - 1)
    summary = monthly.groupby('age_feature')[list(METRICS)].mean()
    boot = paired_intervals(months, flags, seeds, draws)
    intervals = []
    for i, metric in enumerate(METRICS):
        low, high, valid = interval(boot[:, i])
        intervals.append(dict(metric=metric, difference=summary.loc[False, metric] - summary.loc[True, metric],
                              low=low, high=high, valid_draws=valid))
    out.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out / 'age_feature_monthly.csv', index=False)
    summary.to_csv(out / 'age_feature_check.csv')
    pd.DataFrame(intervals).to_csv(out / 'age_feature_intervals.csv', index=False)
    (out / 'age_feature_manifest.json').write_text(json.dumps(dict(
        sha256=fingerprint, demo=demo, seeds=list(seeds), threads=threads,
        bootstrap_draws=draws, bootstrap_seed=BOOTSTRAP_SEED,
        model='lightgbm', method='static', difference='excluded minus included'), indent=2))
    print(f'Age-feature results saved to {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(DEFAULT_SEEDS))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--draws', type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument('--demo', action='store_true', help='Permit a small test fixture, not dissertation data')
    args = parser.parse_args()
    if not 1 <= len(args.seeds) <= 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Supply one to three distinct seeds')
    if any(not 0 <= s < 2**32 for s in args.seeds) or args.threads < 1 or args.draws < 100:
        parser.error('Use valid seeds, positive threads and at least 100 draws')
    if args.demo and args.out.resolve() == Path('results').resolve():
        parser.error('Use a separate --out directory for demo results')
    run(args.data, args.out, args.seeds, args.threads, args.draws, args.demo)


if __name__ == '__main__':
    main()
