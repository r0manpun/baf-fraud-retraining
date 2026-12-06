# Keeping Fraud Detection Accurate and Fair Over Time in Banks

**MSc Masters Project | University of the West of Scotland (London Campus) | 2026**

Research computing artefact: a Python machine-learning framework for evaluating temporal retraining, fraud detection performance and age-related fairness, with a Streamlit results dashboard.

## 1. Project overview

This project investigates whether retraining bank account fraud classifiers over time changes their ability to detect fraud and their false-positive disparities between customers aged under 50 and those aged 50 or above. Four classifiers are evaluated using three chronological training strategies on the synthetic Bank Account Fraud (BAF) Base v2 dataset.

The artefact comprises a reproducible command-line experiment pipeline, statistical analysis, verification scripts and an interactive dashboard. Models can be trained individually. The dashboard reads aggregate files in `results/`, which can be regenerated from the experiment checkpoints; opening the dashboard does not automatically train the models.

## Quick start — view the submitted results
The repository is intended to include the completed aggregate experiment outputs in `results/`. These are saved outputs from the research pipeline, not hard-coded dashboard values. To inspect the submitted findings, **no dataset download, model training, checkpoint generation, bootstrap rerun or comparison command is required**.

1. Clone the public repository using the URL in the dissertation, or select **Code → Download ZIP** on GitHub and extract it.
2. Open a terminal in the repository root (the folder containing `app.py`). Create a Python 3.13 virtual environment and install dependencies

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows (Command Prompt)

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Launch the dashboard:

```bash
python -m streamlit run app.py
```

## 2. Repository contents

```text
.
├── app.py                     # Streamlit dashboard
├── dashboard_data.py          # Loads aggregate results
├── charts.py                  # Interactive charts
├── live_experiment.py         # Optional single-window demonstration
├── experiment.py              # Main training entry point
├── compare.py                 # Statistical analysis and plots
├── verify_reference.py        # Independent verification entry point
├── requirements.txt           # Python dependencies
├── README.md                  # This guide
├── TEST_REPORT.txt            # Historical test report
├── fraud_retraining/          # Research implementation
├── tests/test_protocol.py     # Automated tests
├── data/                      # Place Base.csv here
├── runs/                      # Created during training
└── results/                   # Saved/generated aggregate outputs
```

The raw dataset and full training checkpoints are not distributed in the supplied archive. The archive includes saved main benchmark aggregates for inspection; they are not evidence of a fresh execution by the reader.

## 3. Installation

Use Python 3.13 (the saved experiment manifest records Python 3.13.5). Run the commands from the repository root, where `app.py` is located. A CPU-based computer with sufficient memory and disk space for the dataset and model training is required; Random Forest may be particularly resource intensive.

Clone the public GitHub repository using the URL supplied with the dissertation, or use GitHub's **Code → Download ZIP** option and extract the archive.

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows (Command Prompt)

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, LightGBM may require the OpenMP runtime. If Homebrew is installed, use `brew install libomp` if an OpenMP-related error occurs.

The requirements file pins NumPy, pandas, SciPy, scikit-learn, XGBoost, LightGBM, Matplotlib, Altair, Streamlit and threadpoolctl. Package installation on a new machine has not been independently verified for this archive.

## 4. Dataset

Download **Base.csv** from the [Bank Account Fraud Dataset, Kaggle version 2](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/versions/2?select=Base.csv). Place the original, unmodified file at `data/Base.csv`. Do not use the other BAF variants for reproducing this benchmark.

| Property | Value |
|---|---|
| Applications | 1,000,000 |
| Columns | 32 |
| Fraud cases | 11,029 |
| Month indices | 0–7 |
| Target | `fraud_bool` |
| Audit attribute | `customer_age` |
| Age groups | Under 50 and 50+ |

Expected SHA-256 (from `fraud_retraining/data.py` and the saved manifest):

```text
7bf10a37ce07e72e14c1b09e5efee3d27261baff4facc7da767b0474dcf9b809
```

To check the checksum on any platform:

```bash
python -c "from pathlib import Path; from fraud_retraining.data import dataset_fingerprint; print(dataset_fingerprint(Path('data/Base.csv')))"
```

Keep the source CSV unchanged, including row order. Obtain the dataset directly from its authors and follow their applicable licence and access terms. Do not publish the CSV or row-level outputs without checking those terms.

## 5. Research methodology

| Setting | Configuration |
|---|---|
| Classifiers | Logistic Regression, Random Forest, XGBoost, LightGBM |
| Strategies | Static, Expanding, Sliding (two months) |
| Random seeds | 42, 123, 2026 |
| Main-model predictors | 29; age, month and target excluded |
| Validation FPR cap | 5% |
| Bootstrap draws | 2,000 (seed 917) |
| Unique model fits | 108 |
| Monthly evaluation records | 180 |

### Chronological splitting

| Test month | Validation month | Static | Expanding | Sliding |
|---|---|---|---|---|
| 3 | 2 | 0–1 | 0–1 | 0–1 |
| 4 | 3 | 0–1 | 0–2 | 1–2 |
| 5 | 4 | 0–1 | 0–3 | 2–3 |
| 6 | 5 | 0–1 | 0–4 | 3–4 |
| 7 | 6 | 0–1 | 0–5 | 4–5 |

All eight months contribute to the protocol, but only months 3–7 are test months. Preprocessing is fitted on training data only. Categorical predictors are one-hot encoded, numeric missing values are median-imputed where necessary, and logistic regression uses numeric scaling. The initial training window is shared across the three strategies, avoiding redundant fits. The validation threshold is selected from genuine scores to cap validation FPR at 5%; only scores strictly above the threshold are flagged. The threshold is applied unchanged to the following test month, whose FPR may differ from 5%. Static model parameters remain fixed, but its threshold is recalculated each month.

### Evaluation and fairness

- **Recall:** TP / (TP + FN), the proportion of fraud correctly flagged.
- **False-positive rate (FPR):** FP / (FP + TN), the proportion of genuine applications incorrectly flagged.
- **Age-group FPR:** false positives divided by genuine applications in each age group.
- **Fairness ratio:** FPR under 50 divided by FPR age 50+. A value of 1 indicates equal group FPR, below 1 indicates a higher FPR for older customers, and above 1 indicates a higher FPR for younger customers. Undefined ratios are recorded as missing.
- **Distance from parity:** absolute difference between the fairness ratio and 1, calculated before averaging.

Age is retained for fairness auditing even though it is excluded from the main models' predictors. Removing age does not guarantee fairness because other variables may act as proxies.

Paired stratified bootstrap intervals share sampled test cases across methods and seeds, conditional on the observed months and fitted models. Directional claims require a paired interval excluding zero and non-overlapping marginal intervals. Comparisons are exploratory, not adjusted for multiplicity, and do not guarantee future deployment performance.

## 6. Reproduce the experiment

Train each classifier separately. Each command evaluates all three strategies, five test months and three default seeds. The forest uses 100 trees by default. Adjust thread counts to suit the available CPU; use a new run directory if changing configurations. Avoid simultaneous processes writing to the same model directory.

### Logistic Regression

```bash
python experiment.py --data data/Base.csv --out runs --model logistic --threads 1
```

### Random Forest

```bash
python experiment.py --data data/Base.csv --out runs --model forest --threads 6
```

### XGBoost

```bash
python experiment.py --data data/Base.csv --out runs --model xgboost --threads 1
```

### LightGBM

```bash
python experiment.py --data data/Base.csv --out runs --model lightgbm --threads 1
```

Each model generates 27 unique fits and 45 monthly evaluation records. Checkpoints and prediction flags are stored under `runs/<model>/`; completed windows can be reused with matching configurations. Do not delete them before comparison and verification.

### Generate comparisons

After all four models complete:

```bash
python compare.py --data data/Base.csv --runs runs --out results
```

To analyse just one completed model or a subset without overwriting the full dashboard results:

```bash
python compare.py --data data/Base.csv --runs runs --out results_logistic --models logistic
python compare.py --data data/Base.csv --runs runs --out results_partial --models logistic forest
```

The current dashboard assumes all four models are present in `results/`; use partial directories for standalone analysis rather than replacing its complete results. Each comparison command replaces the aggregate files in its selected output directory, not the training checkpoints.

For a short pilot, add `--seeds 42` to each chosen training command and use separate run and output directories. Do not mix pilot and full benchmark results. The full verifier requires the complete default benchmark.

## 7. Supplementary age-feature sensitivity analysis

The dashboard includes a controlled static LightGBM comparison with age included versus age excluded. This is separate from the main age-group audit and is intended to isolate the effect of using age as a predictor while holding the training strategy, chronological splits and seeds constant.

**Archive limitation:** the latest supplied ZIP does not contain the supplementary experiment script or its CSV outputs. The separately supplied `age_feature_experiment.py` must be placed in the repository root and checked before the following command can be used:

```bash
python age_feature_experiment.py --data data/Base.csv --out results --threads 1
```

That supplementary script is designed to produce `age_feature_check.csv`, `age_feature_intervals.csv`, `age_feature_monthly.csv` and `age_feature_manifest.json` using six static LightGBM fits and 30 monthly evaluations. The first two files are required by the dashboard's age-feature section. These are additional to the main benchmark counts. Do not substitute fabricated or unrelated results if the files are missing. The full BAF execution of this supplementary script has not been verified here.

## 8. Verify the experiment and run tests

After completing the full benchmark and comparison, verify the saved prediction flags and aggregate metrics:

```bash
python verify_reference.py --data data/Base.csv --runs runs --out results > results/verification.txt
```

Check the command completed successfully and inspect the transcript. The verifier checks coverage, confusion counts, age-group metrics, identical initial-window predictions, validation caps, aggregate means and bootstrap interval rules. Despite the script name, it verifies the supplied output directory against run checkpoints.

Run the protocol-only tests without needing the dataset:

```bash
python -m unittest discover -s tests -p test_protocol.py -k ProtocolTests -v
```

The complete test suite can be invoked with:

```bash
python -m unittest discover -s tests -v
```

## 9. Launch the dashboard

After generating the main results and supplementary age-feature outputs and saving the verification transcript:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically. Stop the server with Ctrl+C.

The dashboard reads `results/` relative to the source directory through `dashboard_data.py`. Its main comparison screens display saved CSV values, interactive charts, monthly metrics, fairness audits and statistical comparisons. The optional **Live experiment** screen trains a single selected window and does not replace the full aggregate files. For a quick live demonstration, choose Logistic Regression, Static, test month 3 and seed 42.

The current application caches loaded aggregate data. After regenerating results, restart Streamlit or clear its cache and rerun the application to avoid displaying stale values. Do not run comparison while reading the same output files in the dashboard.

## 10. Output files

| File in `results/` | Purpose | Producer |
|---|---|---|
| `monthly_metrics.csv` | 180 monthly records for the full benchmark, including thresholds and confusion counts | `compare.py` |
| `summary.csv` | 12 model-strategy summaries and confidence intervals | `compare.py` |
| `paired_comparisons.csv` | 24 within-model contrasts of recall and parity distance | `compare.py` |
| `data_profile.csv` | Monthly age-group counts and fraud prevalence | `compare.py` |
| `manifest.json` | Dataset checksum, seeds, software versions and settings | `compare.py` |
| `recall.png`, `ratio.png`, `test_fpr.png` | Monthly performance and fairness plots | `compare.py` |
| `age_feature_check.csv` | Mean metrics with and without age | Supplementary age script (add separately) |
| `age_feature_intervals.csv` | Paired differences and confidence intervals | Supplementary age script (add separately) |
| `age_feature_monthly.csv` | 30 supplementary monthly evaluations | Supplementary age script (add separately) |
| `age_feature_manifest.json` | Supplementary experiment provenance | Supplementary age script (add separately) |
| `verification.txt` | Verification transcript | `verify_reference.py` with output redirection |

## 11. Code organisation

| Component | Main inputs | Outputs / responsibility |
|---|---|---|
| `experiment.py` / `fraud_retraining/training.py` | Dataset, model, seeds, threads | Checkpoints, prediction flags, monthly metrics |
| `fraud_retraining/data.py` | BAF CSV | Monthly predictors, labels, audit groups and fingerprint |
| `fraud_retraining/protocol.py` | Model and test-month configuration | Chronological training and validation plan |
| `fraud_retraining/models.py` | Training features and estimator settings | Preprocessing and classifiers |
| `fraud_retraining/metrics.py` | Scores, labels, age groups | Thresholds, performance and fairness metrics |
| `fraud_retraining/checkpoints.py` | Run configurations and flags | Saved checkpoint and prediction files |
| `compare.py` / `fraud_retraining/analysis.py` | Dataset and completed runs | Summary tables, paired contrasts, profile and plots |
| `fraud_retraining/bootstrap.py` | Paired prediction flags and labels | Bootstrap intervals |
| `verify_reference.py` / `fraud_retraining/verification.py` | Dataset, runs and results | Independent coverage and count checks |
| `tests/test_protocol.py` | Small arrays, protocol and aggregate tables | Automated test outcomes |
| `app.py`, `dashboard_data.py`, `charts.py` | Generated aggregate tables and user selections | Streamlit visualisations |
| `live_experiment.py` | Dataset and selected model/window/seed | Single-window live evaluation |

## 12. Limitations and responsible use

This is an academic research prototype, not a production banking system. The dataset is synthetic; findings may not generalise to real customers or future time periods. Equal age-group FPR is one fairness criterion and does not establish overall fairness. The main models are not hyperparameter-tuned, and results depend on the dataset, temporal protocol and software environment.

The supplied archive contains main benchmark aggregates but lacks the dataset, prediction checkpoints and supplementary age-feature CSVs. Full reproduction and complete dashboard operation require the steps above. No new full-data training, dependency installation or end-to-end dashboard test was conducted when preparing this README. The documented missing-file and test-path issues must be resolved before claiming the complete artefact is ready for assessment.

## 13. Dataset citation

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R.P., Gama, J. and Bizarro, P. (2022) ‘Turning the tables: biased, imbalanced, dynamic tabular datasets for ML evaluation’, *Advances in Neural Information Processing Systems*, 35, pp. 33563–33575. https://doi.org/10.52202/068431-2432

Dataset: https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/versions/2

The dashboard also includes a descriptive comparison with Topal et al. (2025), linked at https://doi.org/10.21428/594757db.fca1c492. Different temporal splits and operating points limit direct comparability.
