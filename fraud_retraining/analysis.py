"""Compare completed runs and export the tables, figures and manifest."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .bootstrap import bootstrap, summarise
from .charts import charts
from .checkpoints import read_json, write_json
from .data import TARGET, TIME, age_50_plus, dataset_fingerprint, load_audit_labels
from .protocol import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, METHODS, MODELS, TEST_MONTHS


def load_run(directory: Path, model: str, fingerprint: str):
    config = read_json(directory / "config.json")
    if config["sha256"] != fingerprint:
        raise ValueError(f"{model}: row order or dataset differs from the training file")
    rows = pd.read_csv(directory / "monthly.csv")
    observed = set(rows[["seed", "method", "month"]].itertuples(index=False, name=None))
    expected = set(product(config["seeds"], METHODS, TEST_MONTHS))
    if observed != expected or len(rows) != len(expected):
        raise ValueError(f"{model}: requires one result per seed, method and test month")
    rows["distance"] = (rows.ratio - 1).abs()
    return config, rows


def data_profile(labels: pd.DataFrame) -> pd.DataFrame:
    age_band = np.where(age_50_plus(labels), "50+", "under 50")
    profile = labels.assign(age_band=age_band).groupby([TIME, "age_band"])[TARGET].agg(
        rows="size", fraud="sum",
    )
    return profile.assign(genuine=profile.rows - profile.fraud, prevalence=profile.fraud / profile.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    args = parser.parse_args()
    if args.draws < 100 or len(args.models) != len(set(args.models)):
        parser.error("Supply at least 100 draws and distinct model names")

    fingerprint = dataset_fingerprint(args.data)
    labels = load_audit_labels(args.data)
    monthly_tables, summaries, comparisons, configs = [], [], [], []
    for model in args.models:
        directory = args.runs / model
        config, rows = load_run(directory, model, fingerprint)
        if configs and any(config[key] != configs[0][key] for key in ("seeds", "dataset", "packages")):
            raise ValueError("Use matching seeds, dataset and package versions for all selected models")
        configs.append(config)
        monthly_tables.append(rows)
        draws = bootstrap(directory, model, config["seeds"], labels, args.draws)
        summary, pairs = summarise(rows, draws)
        summaries.extend(summary)
        comparisons.extend(pairs)

    args.out.mkdir(parents=True, exist_ok=True)
    monthly = pd.concat(monthly_tables, ignore_index=True)
    monthly.to_csv(args.out / "monthly_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.out / "paired_comparisons.csv", index=False)
    data_profile(labels).to_csv(args.out / "data_profile.csv")
    write_json(args.out / "manifest.json", dict(
        dataset_release="Kaggle v2" if configs[0]["dataset"] == "BAF Base" else None,
        bootstrap_draws=args.draws, bootstrap_seed=BOOTSTRAP_SEED, configurations=configs,
    ))
    charts(monthly, args.out)
