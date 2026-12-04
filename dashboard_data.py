"""Access the fixed, verified experiment exports used by the demonstration."""

from pathlib import Path
import json

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reference_results"
MODELS = {"logistic": "Logistic regression", "forest": "Random forest",
          "xgboost": "XGBoost", "lightgbm": "LightGBM"}
METHODS = {"static": "Static", "expanding": "Expanding", "sliding": "Sliding"}
METHOD_ORDER = list(METHODS.values())
COLORS = ["#64748B", "#0E766C", "#4169B4"]


def load_results():
    """Load aggregate outputs, preserving the benchmark's original row ordering."""
    summary = pd.read_csv(RESULTS / "summary.csv")
    monthly = pd.read_csv(RESULTS / "monthly_metrics.csv")
    paired = pd.read_csv(RESULTS / "paired_comparisons.csv")
    profile = pd.read_csv(RESULTS / "data_profile.csv")
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    return summary, monthly, paired, profile, manifest


def named(frame):
    return frame.assign(model_name=frame.model.map(MODELS), method_name=frame.method.map(METHODS))


def percent(value):
    return f"{value:.2%}"


def ratio(value):
    return f"{value:.3f}" if pd.notna(value) else "Undefined"
