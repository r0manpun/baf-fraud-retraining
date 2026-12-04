"""Train one classifier and evaluate it across the three retraining strategies."""

import argparse
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .checkpoints import (
    checkpoint_path,
    prediction_key,
    read_json,
    window_key,
    write_checkpoint,
    write_json,
    write_monthly_results,
)
from .data import BASE_V2_SHA256, MonthData, dataset_fingerprint, load_months
from .metrics import choose_threshold, measurements
from .models import make_model, make_preprocessor
from .protocol import DEFAULT_SEEDS, MODELS, evaluation_plan, validation_month

PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "lightgbm", "matplotlib", "threadpoolctl",
)


def score_months(estimator, preprocessor, months, window, targets):
    """Fit once and score the validation and test months needed by this window."""
    features = pd.concat([months[month].features for month in window], ignore_index=True)
    labels = np.concatenate([months[month].labels for month in window])
    start = perf_counter()
    with threadpool_limits(limits=1, user_api="blas"):
        estimator.fit(preprocessor.fit_transform(features), labels)
        fit_seconds = perf_counter() - start
        scores = {}
        for test_month, _ in targets:
            for month in (validation_month(test_month), test_month):
                if month not in scores:
                    transformed = preprocessor.transform(months[month].features)
                    scores[month] = estimator.predict_proba(transformed)[:, 1]
    return scores, len(labels), fit_seconds


def evaluate_window(model, seed, window, targets, months, scores, train_n, fit_seconds):
    rows = []
    predictions = {}
    for month, method in targets:
        validation = validation_month(month)
        validation_labels = months[validation].labels
        validation_scores = scores[validation]
        threshold = choose_threshold(validation_scores, validation_labels)
        genuine_scores = validation_scores[validation_labels == 0]
        validation_flags = genuine_scores > threshold
        flags = scores[month] > threshold
        test = months[month]

        rows.append(dict(
            model=model, seed=seed, method=method, month=month,
            train_months=window_key(window), train_n=train_n, fit_seconds=fit_seconds,
            validation_month=validation, threshold=threshold,
            validation_genuine=len(genuine_scores), validation_fp=int(validation_flags.sum()),
            validation_fpr=float(validation_flags.mean()),
            validation_boundary_ties=int((genuine_scores == threshold).sum()),
            **measurements(test.labels, test.age_50_plus, flags),
        ))
        predictions[prediction_key(method, month)] = np.packbits(flags)
    return rows, predictions


def train(args: argparse.Namespace, directory: Path, months: list[MonthData], numerical: list[str]):
    plan = evaluation_plan()
    checkpoints = []
    for seed in args.seeds:
        for window, targets in plan.items():
            path = checkpoint_path(directory, args.model, seed, window)
            checkpoints.append(path)
            if path.exists() and path.with_suffix(".npz").exists():
                continue

            estimator = make_model(args.model, seed, args.threads, args.forest_trees)
            preprocessor = make_preprocessor(args.model, numerical)
            scores, train_n, fit_seconds = score_months(estimator, preprocessor, months, window, targets)
            rows, flags = evaluate_window(
                args.model, seed, window, targets, months, scores, train_n, fit_seconds,
            )
            write_checkpoint(path, rows, flags)
            print(f"{args.model} seed {seed} train {window_key(window)}: {fit_seconds:.1f}s", flush=True)
    write_monthly_results(directory, checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--forest-trees", type=int, default=100)
    parser.add_argument("--demo", action="store_true", help="Permit a fixture smaller than official BAF Base")
    args = parser.parse_args()

    if not 1 <= len(args.seeds) <= 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Supply one to three distinct random seeds")
    if any(not 0 <= seed < 2**32 for seed in args.seeds) or min(args.threads, args.forest_trees) < 1:
        parser.error("Use valid nonnegative seeds and positive thread and tree counts")
    fingerprint = dataset_fingerprint(args.data)
    if not args.demo and fingerprint != BASE_V2_SHA256:
        parser.error("Expected the official unmodified Base.csv from Kaggle release v2. See README.md.")

    directory = args.out / args.model
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(
        dataset="demo fixture" if args.demo else "BAF Base",
        sha256=fingerprint, model=args.model, seeds=args.seeds,
        threads=args.threads, forest_trees=args.forest_trees,
        python=platform.python_version(), packages={package: version(package) for package in PACKAGES},
    )
    config_path = directory / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        parser.error("Existing run uses different data, settings or versions. Choose a new output directory.")
    write_json(config_path, config)
    months, numerical = load_months(args.data, args.demo)
    train(args, directory, months, numerical)
