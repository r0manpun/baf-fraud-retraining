# Keeping Fraud Detection Accurate and Fair Over Time in Banks

MSc research software | fraud Base v2 | Python 3.12 | Streamlit

## 1. Overview

This project investigates whether periodically retraining bank account fraud classifiers changes fraud detection and age-related false positive disparities over time. It compares Logistic Regression, Random Forest, XGBoost and LightGBM using static, expanding and two-month sliding training windows. The Streamlit dashboard displays the supplied benchmark results and optionally reruns a selected training window.

The archive preserves the uploaded dashboard, research modules and aggregate reference outputs. Three command-line wrappers and aggregate regression tests have been added to make the existing research package easier to run. No reference results or original research algorithms have been changed.

## 2. Quick start: dashboard (no dataset needed)

Extract the archive and open the folder containing `app.py` in a terminal or VS Code. Install Python 3.12, then run:

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Windows (Command Prompt)**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 if the browser does not open automatically. Stop the server with Ctrl+C. The dashboard reads saved aggregate CSVs; it does not train models merely by displaying the results.


## 3. Dataset and live training

The benchmark uses the official synthetic Bank Account Fraud Base v2 dataset: 1,000,000 applications, 32 columns, 11,029 fraud cases and eight month indices (0–7). Download [Base.csv from the authors' Kaggle v2 release](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/versions/2?select=Base.csv) and place it in `data/Base.csv`.

Expected SHA-256:

```text
7bf10a37ce07e72e14c1b09e5efee3d27261fraudf4facc7da767b0474dcf9b809
```

In the dashboard select **Live experiment**, choose the dataset path, classifier, training strategy, test month and seed, and click the training button. For a short demonstration select Logistic regression, Static, month 3, seed 42. LightGBM on macOS may need `brew install libomp`. The live screen runs a single window and does not overwrite the reference results.

## 4. Full benchmark reproduction

Run from the project root after installing training dependencies and obtaining the exact dataset:

```bash
python experiment.py --data data/Base.csv --out runs --model logistic --threads 1
python experiment.py --data data/Base.csv --out runs --model forest --threads 6
python experiment.py --data data/Base.csv --out runs --model xgboost --threads 1
python experiment.py --data data/Base.csv --out runs --model lightgbm --threads 1
python compare.py --data data/Base.csv --runs runs --out outputs
python verify_reference.py --data data/Base.csv --runs runs --out outputs
```

Defaults: seeds 42, 123, 2026; 100 forest trees; 2,000 bootstrap draws. The forest may be computationally expensive. The code saves checkpoints and resumes completed windows with the same configuration. Use a fresh directory if changing settings. Run at most one process per model per run directory. For a pilot, use `--seeds 42` on all four training commands and a separate run/output directory; the full verification command expects all three seeds. Newly generated outputs are separate from the supplied `reference_results/` directory.

## 5. Chronological research design

| Test month | Validation month | Static training | Expanding training | Sliding training |
|---|---|---|---|---|
| 3 | 2 | 0–1 | 0–1 | 0–1 |
| 4 | 3 | 0–1 | 0–2 | 1–2 |
| 5 | 4 | 0–1 | 0–3 | 2–3 |
| 6 | 5 | 0–1 | 0–4 | 3–4 |
| 7 | 6 | 0–1 | 0–5 | 4–5 |

Training uses 29 predictors. The fraud label, the month index and age are held outside the model inputs. Age is reserved for auditing. Five categorical columns use training-only one-hot encoding with support for unseen categories. Numerical missing values use training medians when needed. Negative sentinel values supplied by the dataset stay as values. Numeric variables are standardised for logistic regression. The four estimators use default learning settings, native class prevalence, and no tuning. The seeds, CPU threads and LightGBM log verbosity are set explicitly. Window 0–1 is fitted once per model and seed and shared across methods at month 3. This gives 108 fits and 180 evaluation rows.

For each validation month, the threshold is the genuine score immediately below the permitted top `floor(n / 20)` flags. Strictly greater scores are flagged. This keeps the realised validation false positive rate at or below 5% and leaves the cutoff ties unflagged. On the following month the same threshold is applied unchanged. Test FPR can move above or below 5%. The static estimator never changes, although its numeric threshold can change each month.

Recall is the share of fraud flagged. Group FPR is the share of genuine applications flagged in that group. The fairness ratio divides the under-50 FPR by the 50+ FPR. A ratio of 1 is parity, and below 1 means older applicants receive more false alerts. An undefined ratio is stored as missing. Distance from parity is the absolute difference between the ratio and 1, computed before averaging.

## 6. Metrics and interpretation

- Recall = TP / (TP + FN): fraction of fraud detected.
- Test FPR = FP / (FP + TN): fraction of genuine applications incorrectly flagged.
- Group FPR: false alerts among genuine applications in the age group.
- Fairness ratio = FPR under 50 / FPR age 50+: 1 means equal group FPR; below 1 indicates a higher false alert rate among older applicants. Undefined ratios are missing.
- Distance from parity = absolute value of (ratio − 1).

The benchmark uses paired stratified bootstrap intervals, preserving shared test cases across methods and seeds. These intervals are conditional on the observed months and fitted models, not guarantees about future deployments. 

## 7. Source code map

| File | Responsibility |
|---|---|
| `app.py` | Dashboard screens and user interaction |
| `dashboard_data.py` | Loads saved result tables |
| `charts.py` | Interactive Altair charts |
| `live_experiment.py` | Runs one selected model window |
| `experiment.py` | Full training CLI wrapper |
| `compare.py` | Analysis CLI wrapper |
| `verify_reference.py` | Independent prediction verification CLI wrapper |
| `fraud_retraining/data.py` | Dataset validation, feature separation, monthly batches |
| `fraud_retraining/protocol.py` | Models, seeds and chronological windows |
| `fraud_retraining/models.py` | Classifiers and training-only preprocessing |
| `fraud_retraining/training.py` | Model fitting, scoring and monthly evaluation |
| `fraud_retraining/metrics.py` | Threshold selection and confusion/fairness metrics |
| `fraud_retraining/checkpoints.py` | Run checkpoints and packed predictions |
| `fraud_retraining/bootstrap.py` | Paired confidence intervals |
| `fraud_retraining/analysis.py` | Aggregation and output export |
| `fraud_retraining/charts.py` | Static benchmark plots |
| `fraud_retraining/verification.py` | Checks metrics against prediction flags |
| `tests/test_protocol.py` | Added protocol and aggregate consistency tests |
| `reference_results/` | Original aggregate results and provenance manifest |
| `DASHBOARD_README.md` | Original dashboard instructions |
| `BENCHMARK_README.md` | Original detailed benchmark methodology |

## 8. Testing and evidence

```bash
python -m unittest discover -s tests -v
```

These tests need only NumPy and pandas and use small arrays and the supplied aggregate tables. They check time windows, shared fits, threshold ties, FPR caps, counts, fairness ratios, month-3 agreement and summary means. They do not reproduce model training or independently validate row-level prediction flags. `reference_results/verification.txt` is the supplied historical verification transcript, not a new run. See `TEST_REPORT.txt` for the checks executed during packaging.

Reference outputs include monthly metrics (180 rows), summaries (12 rows), paired comparisons (24 rows), dataset profile, run manifest and supplementary age-feature tables. The raw dataset, prediction checkpoints, full original test suite, age-feature experiment script and static plot files are not present in the supplied archive. The dashboard can plot the supplied tables; the main benchmark CLI can regenerate static plots after training.

## 9. Results and uncertainty

- `monthly_metrics.csv` stores all model × method × seed × month evaluations, including raw confusion counts, age group counts, thresholds and achieved validation FPR.
- `summary.csv` stores equal-weight means across five months and three seeds, with bootstrap intervals.
- `paired_comparisons.csv` stores all three within-model method contrasts for recall and distance from parity. A positive recall difference favours the second method. A negative distance difference favours the second method.
- `data_profile.csv` stores monthly group sizes and fraud counts.
- `manifest.json` records the dataset checksum, software, seeds, model settings relevant to replication and bootstrap configuration.
- `recall.png`, `ratio.png` and `test_fpr.png` plot monthly seed means. `fit_log.txt` and protocol test output in the reference results record execution evidence.

The 2,000-draw bootstrap resamples test cases within each month by fraud status and, for genuine cases, age group. All methods and seeds for one classifier use the same sampled test rows in each draw. A multinomial over joint binary prediction patterns yields the same conditional distribution as explicitly resampling rows. Percentile intervals describe variation conditional on these months, fitted models and chosen thresholds. They do not estimate the variation across future months, new training samples or independent deployments. A directional claim requires both a paired interval that excludes zero and non-overlapping marginal intervals. Comparisons are exploratory and intervals are not adjusted for multiple comparisons.


## 10. Reproducibility, ethics and academic submission

Dataset citation: Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R.P., Gama, J. and Bizarro, P. (2022) ‘Turning the tables: biased, imbalanced, dynamic tabular datasets for ML evaluation’, *Advances in Neural Information Processing Systems*, 35, pp. 33563–33575. https://doi.org/10.52202/068431-2432

Jesus, S., Pombal, J., Alves, D., Cruz, A., Saleiro, P., Ribeiro, R.P., Gama, J. and Bizarro, P. (2022) ‘Turning the tables: biased, imbalanced, dynamic tabular datasets for ML evaluation’, *Advances in Neural Information Processing Systems*, 35, pp. 33563–33575. [Paper](https://doi.org/10.52202/068431-2432).

The Kaggle v2 metadata identifies the download as CC BY-NC-SA 4.0. The publisher’s older [datasheet](https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf) lists CC BY-NC-ND 4.0. The package includes code and aggregate outputs. Obtain the CSV directly from the publisher’s release and confirm terms with them before redistributing a dataset copy or adaptation. The benchmark is synthetic and should be used for academic evaluation only. Confirm the university’s ethics requirements with the supervisor.
