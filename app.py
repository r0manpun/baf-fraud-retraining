"""BAF research demonstration. Launch with: python -m streamlit run app.py."""

from pathlib import Path

import pandas as pd
import streamlit as st

from charts import age_bars, monthly_line, tradeoff
from dashboard_data import ROOT, RESULTS, MODELS, METHODS, load_results, named, percent, ratio

st.set_page_config(page_title="Fraud & Fairness | MSc Research", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {max-width: 1400px; padding-top: 2.3rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #E2E8F0;}
[data-testid="stMetric"] {background: #FFFFFF; padding: 1rem 1.1rem;
    border: 1px solid #E2E8F0; border-radius: 12px;}
[data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -0.045em;}
.hero {padding: 1.6rem 2rem; border-radius: 15px; background: #172D43; color: #FFFFFF;
       margin-bottom: 1.25rem;}
.hero h1 {color: #FFFFFF; font-size: 2.25rem; line-height: 1.2; margin: .2rem 0 .45rem;
          letter-spacing: -.04em; padding: 0;}
.hero p {color: #D0DEE9; font-size: 1rem; margin: 0;}
.hero .eyebrow {font-size: .78rem; font-weight: 600; text-transform: uppercase;
                letter-spacing: .12em; color: #80D8C5; margin-bottom: .4rem;}
.timeline {display: grid; grid-template-columns: repeat(8, minmax(0,1fr)); gap: 5px; margin: .5rem 0 1rem;}
.timeline-cell {text-align: center; border-radius: 6px; padding: .6rem .15rem;
    font-size: .75rem; font-weight: 600; border: 1px solid #E2E8F0;}
.timeline-cell b {display: block; font-size: 1.05rem;}
.train {background: #D9F0E8; color: #0C655A;}
.valid {background: #FCE8CF; color: #80521F;}
.test {background: #DCE8FA; color: #264E87;}
.unused {background: #EDF1F5; color: #728094;}
@media (max-width: 720px) {.hero {padding: 1rem;} .hero h1 {font-size: 1.7rem;} .timeline-cell {font-size: .6rem;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def data():
    return load_results()


summary, monthly, paired, profile, manifest = data()

with st.sidebar:
    st.markdown("### Fraud & Fairness")
    st.caption("Roman Pun · MSc research")
    page = st.radio("Navigate", ["Overview", "Experiment replay", "Literature & fairness", "Live experiment"])
    st.divider()
    model = st.selectbox("Classifier", list(MODELS), index=3, format_func=MODELS.get)
    method = st.selectbox("Training strategy", list(METHODS), index=1, format_func=METHODS.get)
    st.caption("BAF Base v2 · synthetic bank applications")
    st.markdown("**Study protocol**")
    st.markdown("8 months  ·  4 models  ·  3 strategies  \n3 seeds  ·  180 evaluations")
    st.caption("Separate validation month · 5% maximum validation FPR")


def hero(title, description, eyebrow="MSc research demonstration"):
    st.markdown(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1>'
                f'<p>{description}</p></div>', unsafe_allow_html=True)


def metric_cards(row):
    a, b, c, d = st.columns(4)
    a.metric("Fraud recall", percent(row["recall"]), help="Actual fraud cases flagged / all fraud cases.")
    b.metric("Test false-positive rate", percent(row["test_fpr"]),
             help="Genuine test applications wrongly flagged / all genuine test applications.")
    c.metric("Age FPR ratio", ratio(row["ratio"]), help="Under-50 FPR / age-50+ FPR. Parity is 1.")
    d.metric("Age 50+ false alerts", percent(row["fpr_50plus"]),
             help="False-positive rate among genuine applicants aged 50 and over.")


def result_table(frame):
    result = named(frame)
    cols = ["model_name", "method_name", "recall", "test_fpr", "fpr_under50", "fpr_50plus", "ratio"]
    result = result[cols].rename(columns={
        "model_name": "Classifier", "method_name": "Strategy", "recall": "Recall",
        "test_fpr": "Test FPR", "fpr_under50": "Under 50 FPR",
        "fpr_50plus": "50+ FPR", "ratio": "Age ratio"})
    for column in ["Recall", "Test FPR", "Under 50 FPR", "50+ FPR"]:
        result[column] = result[column].map(percent)
    result["Age ratio"] = result["Age ratio"].map(ratio)
    st.dataframe(result, hide_index=True, width="stretch")


def timeline(train, validation, test):
    training_months = {int(part) for part in str(train).split("-")}
    cells = []
    for month in range(8):
        if month in training_months:
            label, style = "Train", "train"
        elif month == validation:
            label, style = "Validate", "valid"
        elif month == test:
            label, style = "Test", "test"
        else:
            label, style = "Unused", "unused"
        cells.append(f'<div class="timeline-cell {style}"><b>{month}</b>{label}</div>')
    st.markdown('<div class="timeline">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def evaluation(row, validation=True):
    metric_cards(row)
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame(
            [[int(row["tp"]), int(row["fn"])], [int(row["fp"]), int(row["tn"])]],
            index=["Actual fraud", "Actual genuine"], columns=["Flagged", "Not flagged"])
        st.dataframe(matrix, width="stretch")
        st.caption(f'{int(row["tp"]):,} of {int(row["fraud"]):,} actual fraud cases caught.')
    with right:
        st.subheader("False alerts by age")
        st.altair_chart(age_bars(row), width="stretch")
        st.caption(f'Parity = 1.  Under-50: {int(row["fp_under50"]):,} / {int(row["genuine_under50"]):,}.  '
                   f'Age 50+: {int(row["fp_50plus"]):,} / {int(row["genuine_50plus"]):,}.')
    if validation:
        st.subheader("Validation and testing")
        a, b, c = st.columns(3)
        a.metric("Validation FPR", percent(row["validation_fpr"]))
        b.metric("Validation cutoff", f'{row["threshold"]:.6f}')
        c.metric("Training rows", f'{int(row["train_n"]):,}')
        st.caption(f'{int(row["validation_fp"]):,} false alerts among {int(row["validation_genuine"]):,} '
                   f'genuine validation applications. The same cutoff is used for the following test month. '
                   f'The 5% cap applies to validation, so test FPR may differ.')


if page == "Overview":
    hero("Keeping fraud detection accurate and fair",
         "Explore fraud recall, false alerts and age-group disparity as models are updated over time.")
    selected = summary.query("model == @model and method == @method").iloc[0]
    st.subheader(f"{MODELS[model]} · {METHODS[method]} window")
    st.caption("Mean across test months 3–7 and seeds 42, 123 and 2026.")
    metric_cards(selected)
    monthly_model = named(monthly.query("model == @model").groupby(
        ["model", "method", "month"], as_index=False)[["recall", "test_fpr", "ratio"]].mean())
    left, right = st.columns(2)
    with left:
        st.subheader("Fraud caught over time")
        st.altair_chart(monthly_line(monthly_model, "recall", "Fraud recall", [0, .8]), width="stretch")
    with right:
        st.subheader("Age fairness over time")
        st.altair_chart(monthly_line(monthly_model, "ratio", "Age FPR ratio", [0, 1.05],
                                     reference=1, percentage=False), width="stretch")
    st.subheader("False alerts over time")
    st.altair_chart(monthly_line(monthly_model, "test_fpr", "Test false-positive rate",
                                 [0, .10], reference=.05), width="stretch")
    st.caption("The dotted lines mark equal age-group FPRs and the 5% validation target, respectively.")
    st.divider()
    best_recall = summary.loc[summary.recall.idxmax()]
    best_fairness = summary.loc[summary.distance.idxmin()]
    a, b = st.columns(2)
    a.success(f'**Highest observed recall**  \n{MODELS[best_recall.model]} · {METHODS[best_recall.method]} · '
              f'{percent(best_recall.recall)}')
    b.info(f'**Closest observed age parity**  \n{MODELS[best_fairness.model]} · {METHODS[best_fairness.method]} · '
           f'{ratio(best_fairness.ratio)}')
    st.subheader("Detection and fairness across all configurations")
    st.altair_chart(tradeoff(named(summary)), width="stretch")
    st.caption("Each point represents one of the 12 configurations. The axes focus on the observed range; ideal age parity is 1.")
    result_table(summary)
    st.download_button("Download benchmark summary (CSV)", (RESULTS / "summary.csv").read_bytes(),
                       "summary.csv", "text/csv")

elif page == "Experiment replay":
    hero("Replay an evaluation", "Inspect the training window, validation cutoff and actual test outcomes.",
         "Saved experiment results")
    a, b = st.columns(2)
    month = a.slider("Test month", min_value=3, max_value=7, value=6, step=1)
    seed = b.selectbox("Random seed", [42, 123, 2026])
    rows = monthly.query("model == @model and month == @month and seed == @seed")
    selected = rows.query("method == @method").iloc[0]
    st.subheader(f"{MODELS[model]} · month {month}")
    for policy in METHODS:
        row = rows.query("method == @policy").iloc[0]
        st.markdown(f"**{METHODS[policy]}**" + (" — selected" if policy == method else ""))
        timeline(row.train_months, int(row.validation_month), month)
    st.caption("All three strategies share the initial fit in month 3. The validation cutoff is recalculated for each subsequent month.")
    st.divider()
    st.subheader(f"{METHODS[method]} window — recorded outcome")
    evaluation(selected)
    st.subheader("Compare all three windows for this month")
    result_table(rows)
    st.download_button("Download the selected evaluation (CSV)", selected.to_frame().T.to_csv(index=False),
                       "selected_evaluation.csv", "text/csv")

elif page == "Literature & fairness":
    hero("What does the research add?", "Compare earlier findings, inspect false-alert disparities and the strength of the evidence.",
         "Published research and benchmark results")
    st.subheader("Published comparisons")
    st.markdown("Jesus et al. (2022) used BAF Base and reported age FPR ratios around 0.30 for their top-performing "
                "LightGBM models. Topal et al. (2025) compared retraining strategies on BAF, reporting recall.")
    lit = pd.DataFrame([
        ["Jesus et al. (2022)", "LightGBM (top-performing)", "≈ 0.300", "—"],
        ["Topal et al. (2025)", "LightGBM static", "—", "43.00%"],
        ["Topal et al. (2025)", "LightGBM sliding", "—", "46.00%"],
        ["This study", "LightGBM static", ratio(summary.query("model == 'lightgbm' and method == 'static'").ratio.iloc[0]),
         percent(summary.query("model == 'lightgbm' and method == 'static'").recall.iloc[0])],
        ["This study", "LightGBM sliding", ratio(summary.query("model == 'lightgbm' and method == 'sliding'").ratio.iloc[0]),
         percent(summary.query("model == 'lightgbm' and method == 'sliding'").recall.iloc[0])],
    ], columns=["Source", "Configuration", "Age FPR ratio", "Fraud recall"])
    st.dataframe(lit, hide_index=True, width="stretch")
    st.caption("Descriptive comparison. Published studies used different temporal splits and operating points. "
               "Topal et al. did not report the age FPR ratio in their results table.")
    st.markdown("[Jesus et al. (2022), Figure 2](https://doi.org/10.52202/068431-2432) · "
                "[Topal et al. (2025), Table 2](https://doi.org/10.21428/594757db.fca1c492)")
    st.divider()
    st.subheader("Controlled age-feature comparison")
    age_check = pd.read_csv(RESULTS / "age_feature_check.csv").set_index("age_feature")
    included, held_out = age_check.loc[True], age_check.loc[False]
    intervals = pd.read_csv(RESULTS / "age_feature_intervals.csv").set_index("metric")
    a, b, c = st.columns(3)
    a.metric("Age ratio without age feature", ratio(held_out["ratio"]),
             delta=f'{held_out["ratio"] - included["ratio"]:+.3f}')
    b.metric("Age 50+ FPR without age feature", percent(held_out["fpr_50plus"]),
             delta=f'{(held_out["fpr_50plus"] - included["fpr_50plus"]) * 100:+.2f} pp',
             delta_color="inverse")
    c.metric("Recall without age feature", percent(held_out["recall"]),
             delta=f'{(held_out["recall"] - included["recall"]) * 100:+.2f} pp')
    comparison = pd.DataFrame([
        ["Age included", percent(included["recall"]), percent(included["test_fpr"]),
         percent(included["fpr_under50"]), percent(included["fpr_50plus"]), ratio(included["ratio"])],
        ["Age held out for audit", percent(held_out["recall"]), percent(held_out["test_fpr"]),
         percent(held_out["fpr_under50"]), percent(held_out["fpr_50plus"]), ratio(held_out["ratio"])],
    ], columns=["Static LightGBM", "Recall", "Test FPR", "Under 50 FPR", "50+ FPR", "Age ratio"])
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption(f'Matched static LightGBM, five test months and three seeds. Only the use of age as a model '
               f'feature changed. The paired 95% interval for the age-ratio improvement is '
               f'[{intervals.loc["ratio", "low"]:+.3f}, {intervals.loc["ratio", "high"]:+.3f}]. '
               f'This measures the age-feature effect under this protocol.')
    st.divider()
    selected = summary.query("model == @model and method == @method").iloc[0]
    st.subheader(f"Age-group audit · {MODELS[model]} / {METHODS[method]}")
    metric_cards(selected)
    st.altair_chart(age_bars(selected), width="stretch")
    st.caption("These rates are means across five months and three seeds. The mean individual ratio can differ from the ratio of mean FPRs.")
    st.subheader("Within-model paired comparisons")
    compare_rows = paired.query("model == @model").copy()
    compare_rows["First"] = compare_rows["first"].map(METHODS)
    compare_rows["Second"] = compare_rows["second"].map(METHODS)
    compare_rows["Metric"] = compare_rows["metric"].map({"recall": "Recall (pp)", "distance": "Distance from parity"})
    for key in ["second_minus_first", "low", "high"]:
        compare_rows[key] = [f"{value * 100:+.2f}" if metric == "recall" else f"{value:+.3f}"
                             for value, metric in zip(compare_rows[key], compare_rows.metric)]
    compare_rows["Clears interval rule"] = compare_rows["directional_claim"].map({True: "Yes", False: "No"})
    st.dataframe(compare_rows[["First", "Second", "Metric", "second_minus_first", "low", "high",
                               "Clears interval rule"]].rename(columns={
        "second_minus_first": "Change", "low": "95% low", "high": "95% high"}),
        hide_index=True, width="stretch")
    st.caption("Change is second minus first. Higher recall and lower distance from parity are preferred. "
               "The interval rule requires a paired interval excluding zero and non-overlapping marginal intervals. "
               "Intervals are conditional on these fitted models and test months.")
    st.subheader("Dataset profile")
    st.metric("Total synthetic applications", f"{profile.rows.sum():,}")
    st.metric("Actual fraud prevalence", percent(profile.fraud.sum() / profile.rows.sum()))
    with st.expander("Benchmark provenance"):
        st.text((RESULTS / "verification.txt").read_text())
        st.json(manifest, expanded=False)
    st.download_button("Download paired comparison evidence", (RESULTS / "paired_comparisons.csv").read_bytes(),
                       "paired_comparisons.csv", "text/csv")

else:
    hero("Run a model live", "Reproduce one selected training window using the original research pipeline.",
         "Optional live training")
    st.markdown("This screen runs an actual classifier fit and evaluation on the exact BAF Base v2 file. "
                "The other pages work immediately using saved results.")
    a, b = st.columns(2)
    month = a.slider("Test month", 3, 7, 3)
    seed = b.selectbox("Random seed", [42, 123, 2026])
    from baf_retraining.protocol import train_months
    training_window = train_months(method, month)
    st.subheader(f"{MODELS[model]} · {METHODS[method]} window")
    timeline("-".join(map(str, training_window)), month - 1, month)
    path_text = st.text_input("Dataset path", value="data/Base.csv",
                              help="Absolute path or relative to this project's folder.")
    path = Path(path_text).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if not path.is_file():
        st.info("Download the official BAF Base v2 CSV and place it in the path above. "
                "Live training also needs the optional training dependencies.")
    st.caption("Random forest takes the longest; for a short viva choose logistic regression and test month 3.")
    if st.button("Train and evaluate selected window", type="primary", disabled=not path.is_file()):
        try:
            from live_experiment import run_window
            with st.spinner("Loading data, fitting the selected model and scoring the validation/test months..."):
                row, versions = run_window(path, model, method, month, seed)
            st.session_state.live_run = {"row": row, "versions": versions}
        except (ImportError, FileNotFoundError, ValueError) as error:
            st.error(f"Live run could not complete: {error}")
    if "live_run" in st.session_state:
        run = st.session_state.live_run
        row = run["row"]
        st.subheader(f"Last completed live run — {MODELS[row['model']]} / {METHODS[row['method']]} "
                     f"/ month {row['month']} / seed {row['seed']}")
        evaluation(row)
        st.caption(f"Model fit time: {row['fit_seconds']:.1f} seconds (excludes data loading and scoring).")
        reference = monthly[
            (monthly.model == row["model"]) & (monthly.method == row["method"]) &
            (monthly.month == row["month"]) & (monthly.seed == row["seed"])]
        expected = reference.iloc[0]
        exact = all(abs(float(row[key]) - float(expected[key])) < 1e-10
                    for key in ("recall", "test_fpr", "ratio", "tp", "fp", "tn", "fn"))
        if exact:
            st.success("Live recall, FPR, age ratio and confusion counts match the saved evaluation.")
        else:
            st.info("Live results differ from the saved reference. Check software versions and the machine's execution settings.")
        with st.expander("Live-run software versions"):
            st.json(run["versions"])
        st.download_button("Download live evaluation", pd.DataFrame([row]).to_csv(index=False),
                           "live_evaluation.csv", "text/csv")
