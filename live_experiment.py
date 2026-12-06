"""Run one genuine benchmark window through the existing research code."""

from pathlib import Path
from importlib.metadata import version

from fraud_retraining.data import BASE_V2_SHA256, dataset_fingerprint, load_months
from fraud_retraining.models import make_model, make_preprocessor
from fraud_retraining.protocol import train_months
from fraud_retraining.training import evaluate_window, score_months, PACKAGES


def run_window(path: Path, model: str, method: str, month: int, seed: int):
    """Use the same preprocessing, model settings, cutoff and metrics as the benchmark."""
    if not path.is_file():
        raise FileNotFoundError("Place the official Base.csv in the specified folder.")
    if dataset_fingerprint(path) != BASE_V2_SHA256:
        raise ValueError("The CSV does not match the official BAF Base v2 dataset fingerprint.")
    months, numerical = load_months(path, demo=False)
    threads = 6 if model == "forest" else 1
    estimator = make_model(model, seed, threads, 100)
    preprocessor = make_preprocessor(model, numerical)
    window = train_months(method, month)
    targets = [(month, method)]
    scores, train_n, elapsed = score_months(estimator, preprocessor, months, window, targets)
    rows, _ = evaluate_window(model, seed, window, targets, months, scores, train_n, elapsed)
    return rows[0], {package: version(package) for package in PACKAGES}
