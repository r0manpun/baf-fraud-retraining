"""Shared settings and chronological evaluation plan."""

MODELS = ("logistic", "forest", "xgboost", "lightgbm")
METHODS = ("static", "expanding", "sliding")
DATA_MONTHS = range(8)
TEST_MONTHS = range(3, 8)
DEFAULT_SEEDS = (42, 123, 2026)
VALIDATION_FPR_PERCENT = 5
AGE_BOUNDARY = 50
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 917


def validation_month(test_month: int) -> int:
    return test_month - 1


def train_months(method: str, test_month: int) -> tuple[int, ...]:
    validation = validation_month(test_month)
    if method == "static":
        return (0, 1)
    if method == "expanding":
        return tuple(range(validation))
    if method == "sliding":
        return (validation - 2, validation - 1)
    raise ValueError(f"Unknown method {method}")


def evaluation_plan() -> dict[tuple[int, ...], list[tuple[int, str]]]:
    """Group evaluations by training window in first-use order."""
    plan = {}
    for month in TEST_MONTHS:
        for method in METHODS:
            window = train_months(method, month)
            plan.setdefault(window, []).append((month, method))
    return plan
