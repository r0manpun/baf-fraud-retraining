"""Interactive charts with consistent method colors and metric scales."""

import altair as alt
import pandas as pd

from dashboard_data import METHOD_ORDER, COLORS


def method_color():
    return alt.Color("method_name:N", title="Training strategy",
                     scale=alt.Scale(domain=METHOD_ORDER, range=COLORS),
                     legend=alt.Legend(orient="bottom", direction="horizontal"))


def monthly_line(frame, field, title, domain, reference=None, percentage=True):
    format_string = ".0%" if percentage else ".2f"
    line = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(size=68), strokeWidth=2.5).encode(
        x=alt.X("month:O", title="Test month", sort=[3, 4, 5, 6, 7]),
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=domain),
                axis=alt.Axis(format=format_string)),
        color=method_color(),
        tooltip=[alt.Tooltip("method_name:N", title="Strategy"),
                 alt.Tooltip("month:O", title="Month"),
                 alt.Tooltip(f"{field}:Q", title=title, format=".2%" if percentage else ".3f")],
    )
    chart = line
    if reference is not None:
        rule = alt.Chart(pd.DataFrame({"target": [reference]})).mark_rule(
            strokeDash=[5, 4], color="#94A3B8", strokeWidth=1.6
        ).encode(y="target:Q")
        chart = line + rule
    return chart.properties(height=255)


def age_bars(row):
    data = pd.DataFrame({
        "Age group": ["Under 50", "Age 50+"],
        "FPR": [row["fpr_under50"], row["fpr_50plus"]],
    })
    chart = alt.Chart(data).mark_bar(size=38, cornerRadiusEnd=5).encode(
        y=alt.Y("Age group:N", title=None, sort=["Under 50", "Age 50+"]),
        x=alt.X("FPR:Q", title="Genuine applications falsely flagged",
                axis=alt.Axis(format=".0%"), scale=alt.Scale(zero=True)),
        color=alt.Color("Age group:N", scale=alt.Scale(domain=["Under 50", "Age 50+"],
                                                      range=["#4169B4", "#C38344"]), legend=None),
        tooltip=[alt.Tooltip("Age group:N"), alt.Tooltip("FPR:Q", format=".2%")],
    )
    return (chart + chart.mark_text(align="left", dx=5, color="#15273B", fontSize=13)
            .encode(text=alt.Text("FPR:Q", format=".2%"), color=alt.value("#15273B"))).properties(height=125)


def tradeoff(frame):
    return alt.Chart(frame).mark_circle(size=135, opacity=.85, stroke="white", strokeWidth=1).encode(
        x=alt.X("recall:Q", title="Fraud recall", axis=alt.Axis(format=".0%"),
                scale=alt.Scale(domain=[.44, .58])),
        y=alt.Y("ratio:Q", title="Age FPR ratio", scale=alt.Scale(domain=[.30, .52])),
        color=method_color(),
        shape=alt.Shape("model_name:N", title="Classifier",
                        legend=alt.Legend(orient="right")),
        tooltip=[alt.Tooltip("model_name:N", title="Classifier"),
                 alt.Tooltip("method_name:N", title="Strategy"),
                 alt.Tooltip("recall:Q", format=".2%"), alt.Tooltip("ratio:Q", format=".3f"),
                 alt.Tooltip("test_fpr:Q", title="Test FPR", format=".2%")],
    ).properties(height=330)
