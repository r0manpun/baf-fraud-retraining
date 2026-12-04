# Fraud & Fairness — Streamlit demonstration

A local interactive dashboard for the MSc project **Keeping Fraud Detection Accurate and Fair Over Time in Banks**.

## Quick start (macOS / Linux)

Extract this ZIP, open Terminal in the `BAF_Streamlit_Demo` directory, and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, create the environment using `py -3.12 -m venv .venv` and activate it using `.venv\Scripts\activate` (Command Prompt), then use the same pip and Streamlit commands. Streamlit opens a browser at http://localhost:8501. If it does not open automatically, visit the address shown in the terminal. Stop it with Ctrl+C.

The dashboard works offline after dependency installation. The included CSVs and manifest are copied from the verified benchmark. No dataset download or model training is needed to explore the saved results.

## Demonstration screens

| Screen | What to demonstrate |
| --- | --- |
| **Overview** | Select LightGBM and Expanding on the sidebar. Explain recall (54.02%), test FPR (5.68%), age ratio (0.437), and the three monthly series. Compare XGBoost Sliding (ratio 0.465). |
| **Experiment replay** | Move test month from 3 to 6. Show that the three methods share a model in month 3, then use different training windows. Select seed 42 and explain the actual confusion matrix and previous-month threshold. |
| **Literature & fairness** | Compare published results with this benchmark, show the matched age-feature experiment (age ratio 0.360 to 0.443), inspect age-group rates and explain the paired confidence intervals. Published comparisons are descriptive because evaluation designs differ. |
| **Live experiment** | Optionally fit one real model and evaluate it on the official Base dataset, then compare the output with its saved reference row. |

The replay always shows actual previously calculated aggregate metrics. The live screen invokes the original research model-building, scoring and measurement functions.

## Optional: live training

Install the additional training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

Download the official [BAF Base v2 dataset](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022/versions/2?select=Base.csv), extract it, and place the exact file at `data/Base.csv` (or enter its absolute path in the Live experiment screen). Python 3.12 and the recorded package versions match the benchmark. The application verifies the dataset's SHA-256 before training. LightGBM may need the OpenMP runtime, for example `brew install libomp` on macOS.

For a short viva, choose Logistic regression, Static, month 3 and seed 42. Click **Train and evaluate selected window**. Data loading and the model fit may take several seconds or longer depending on your computer. Random forest can take substantially longer. The live run executes one training window on your computer and displays aggregate results; it does not replace the saved reference results.

## Files

- `app.py`: Streamlit UI and navigation.
- `charts.py`: interactive Altair charts.
- `dashboard_data.py`: access the saved benchmark tables.
- `live_experiment.py`: call the original model and evaluation functions for one selected window.
- `baf_retraining/`: the existing research package.
- `reference_results/`: verified CSV outputs, run manifest, verification transcript, and the supplementary matched age-feature comparison and bootstrap intervals.
- `BENCHMARK_README.md`: original benchmark methodology. Its command-line instructions apply to the separate full research code archive.

This demonstration is based on synthetic research data and is intended for academic evaluation.
