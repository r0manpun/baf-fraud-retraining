"""Load the BAF data and keep age and labels outside the model inputs."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

from .protocol import AGE_BOUNDARY, DATA_MONTHS

TARGET = "fraud_bool"
AGE = "customer_age"
TIME = "month"
CATEGORIES = ("payment_type", "employment_status", "housing_status", "source", "device_os")
BASE_V2_SHA256 = "7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809"


@dataclass(frozen=True)
class MonthData:
    features: pd.DataFrame
    labels: np.ndarray
    age_50_plus: np.ndarray


def dataset_fingerprint(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def age_50_plus(data: pd.DataFrame) -> np.ndarray:
    return data[AGE].ge(AGE_BOUNDARY).to_numpy()


def load_audit_labels(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=[TIME, TARGET, AGE])


def load_months(path: Path, demo: bool) -> tuple[list[MonthData], list[str]]:
    data = pd.read_csv(path, dtype=dict.fromkeys(CATEGORIES, "category"))
    required = {TARGET, AGE, TIME, *CATEGORIES}
    if not required.issubset(data) or (not demo and data.shape != (1_000_000, 32)):
        raise ValueError("Expected the BAF Base CSV with 1,000,000 rows and 32 columns")
    if set(data[TIME]) != set(DATA_MONTHS) or set(data[TARGET]) != {0, 1}:
        raise ValueError("Expected months 0–7 and binary fraud labels")
    age = data[AGE]
    if age.isna().any() or not np.isfinite(age).all() or age.lt(0).any():
        raise ValueError("Every row must have a valid age for the fairness audit")

    features = data.drop(columns=[TIME, TARGET, AGE])
    numerical = [column for column in features if column not in CATEGORIES]
    numeric_features = features[numerical]
    if numeric_features.select_dtypes(include="number").shape[1] != len(numerical):
        raise ValueError("An unexpected column contains non-numeric values")
    if np.isinf(numeric_features.to_numpy()).any():
        raise ValueError("Numerical features must be finite or missing")

    months = data[TIME].to_numpy()
    labels = data[TARGET].to_numpy()
    older = age_50_plus(data)
    batches = []
    for month in DATA_MONTHS:
        indices = np.flatnonzero(months == month)
        month_labels = labels[indices].astype(np.uint8)
        if set(month_labels) != {0, 1}:
            raise ValueError("Each month must contain both classes")
        batches.append(MonthData(features.iloc[indices], month_labels, older[indices]))
    return batches, numerical
