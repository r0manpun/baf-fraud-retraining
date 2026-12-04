"""Build estimators and preprocessing fitted within each training window."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORIES


def make_model(name: str, seed: int, threads: int, forest_trees: int):
    if name == "logistic":
        return LogisticRegression(random_state=seed)
    if name == "forest":
        return RandomForestClassifier(random_state=seed, n_jobs=threads, n_estimators=forest_trees)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, n_jobs=threads)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=seed, n_jobs=threads, verbosity=-1)
    raise ValueError(f"Unknown model {name}")


def make_preprocessor(model: str, numerical: list[str]) -> ColumnTransformer:
    numeric_steps = [SimpleImputer(strategy="median")]
    if model == "logistic":
        numeric_steps.append(StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    preprocessor = ColumnTransformer([
        ("numeric", make_pipeline(*numeric_steps), numerical),
        ("category", categorical, list(CATEGORIES)),
    ])
    # Preserve column names for the LightGBM sklearn wrapper.
    return preprocessor.set_output(transform="pandas")
