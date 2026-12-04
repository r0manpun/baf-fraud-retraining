"""Read and write the existing JSON and packed-prediction checkpoint format."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import METHODS, train_months


def window_key(window: tuple[int, ...]) -> str:
    return "-".join(map(str, window))


def checkpoint_path(directory: Path, model: str, seed: int, window: tuple[int, ...]) -> Path:
    return directory / f"{model}_{seed}_train_{window_key(window)}.json"


def prediction_key(method: str, month: int) -> str:
    return f"{method}_{month}"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def write_checkpoint(path: Path, rows, predictions):
    pred_path = path.with_suffix(".npz")
    pred_temp = pred_path.with_suffix(".tmp.npz")
    np.savez_compressed(pred_temp, **predictions)
    pred_temp.replace(pred_path)
    write_json(path, rows)


def write_monthly_results(directory: Path, checkpoints: list[Path]):
    rows = [row for path in checkpoints for row in read_json(path)]
    monthly_path = directory / "monthly.csv"
    temp = monthly_path.with_suffix(".tmp")
    pd.DataFrame(rows).sort_values(["seed", "month", "method"]).to_csv(temp, index=False)
    temp.replace(monthly_path)


def flags_for(directory: Path, model: str, seeds, month: int, n: int) -> np.ndarray:
    """Return one column per seed and method, with method varying fastest."""
    columns = []
    for seed in seeds:
        for method in METHODS:
            path = checkpoint_path(directory, model, seed, train_months(method, month))
            with np.load(path.with_suffix(".npz")) as values:
                columns.append(np.unpackbits(values[prediction_key(method, month)], count=n))
    return np.column_stack(columns)
