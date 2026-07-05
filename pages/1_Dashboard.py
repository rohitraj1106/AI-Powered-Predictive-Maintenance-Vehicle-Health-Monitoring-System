"""
Dashboard page - per-vehicle sensor visualizations, health gauge, and data quality.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db as database
from config import SENSOR_COLUMNS, SENSOR_THRESHOLDS
from health_score import calculate_health_score
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards


PLOT_COLORS = {
    "brand": "#155e75",
    "success": "#16a34a",
    "warning": "#d97706",
    "danger": "#dc2626",
    "info": "#2563eb",
}


def polish_chart(fig, height: int = 340):
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter"),
        margin=dict(t=42, b=34, l=48, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    return fig


user_id, vehicle_id = setup_page("Dashboard | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Sensor Intelligence Dashboard",
    "Track operating range, trend quality, and the current composite health score.",
    eyebrow="Dashboard",
)
render_vehicle_banner(vehicle_id, user_id)

df = database.get_sensor_readings(vehicle_id, user_id)

if df.empty:
    st.info("No sensor data is available for this vehicle yet. Upload a CSV to populate the dashboard.")
    st.page_link("pages/2_Upload.py", label="Go to Upload Data")
    st.stop()

date_min = df["timestamp"].min()
date_max = df["timestamp"].max()
missing_values = int(df[SENSOR_COLUMNS].isnull().sum().sum())

render_metric_cards(
    [
        (f"{len(df):,}", "Readings", None, "Sensor rows stored"),
        (date_min.strftime("%Y-%m-%d") if pd.notna(date_min) else "N/A", "First Reading", None, "Start of series"),
        (date_max.strftime("%Y-%m-%d") if pd.notna(date_max) else "N/A", "Latest Reading", None, "Most recent row"),
        (str(missing_values), "Missing Values", "#d97706" if missing_values else "#16a34a", "Across sensors"),
    ]
)

st.markdown("---")
st.markdown("### Current Health")

latest = df.iloc[-1]
latest_pred = database.get_latest_prediction(vehicle_id, user_id)
failure_prob = latest_pred.failure_prob if latest_pred else None
health_result = calculate_health_score(latest.to_dict(), failure_prob)

score = health_result["score"]
band = health_result["band_name"]
band_color = health_result["band_color"]

col_gauge, col_details = st.columns([1.05, 1.95])

with col_gauge:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 34, "color": band_color}},
            gauge={
                "axis": {"range": [0, 100], "dtick": 20, "tickcolor": "#6b7280"},
                "bar": {"color": band_color, "thickness": 0.28},
                "bgcolor": "rgba(255,255,255,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 60], "color": "rgba(220,38,38,0.14)"},
                    {"range": [60, 80], "color": "rgba(217,119,6,0.15)"},
                    {"range": [80, 95], "color": "rgba(37,99,235,0.12)"},
                    {"range": [95, 100], "color": "rgba(22,163,74,0.12)"},
                ],
            },
            title={"text": f"<b>{band}</b>", "font": {"size": 15, "color": band_color}},
        )
    )
    fig_gauge.update_layout(
        height=290,
        margin=dict(t=40, b=12, l=28, r=28),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter"},
    )
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_details:
    render_metric_cards(
        [
            (f"{health_result['avg_sensor_health']}/100", "Sensor Health", None, "Range-based score"),
            (
                f"{health_result['model_score']}/100" if health_result["model_score"] is not None else "N/A",
                "Model Score",
                None,
                "Train a model to enable",
            ),
        ]
    )
    st.caption(f"Formula: {health_result['breakdown']['formula']}")

    st.markdown("#### Per-Sensor Health")
    sensor_scores = health_result["sensor_scores"]
    score_cols = st.columns(5)
    for i, (sensor, info) in enumerate(sensor_scores.items()):
        label = SENSOR_THRESHOLDS[sensor]["label"]
        score_val = info["score"]
        color = PLOT_COLORS["success"] if score_val >= 80 else PLOT_COLORS["warning"] if score_val >= 60 else PLOT_COLORS["danger"]
        with score_cols[i % 5]:
            st.markdown(
                f"""
            <div class="mini-score">
                <div class="score-value" style="color:{color};">{score_val:.0f}</div>
                <div class="score-label">{label}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

st.markdown("---")
st.markdown("### Sensor Trends")

selected_sensors = st.multiselect(
    "Select sensors",
    options=SENSOR_COLUMNS,
    default=SENSOR_COLUMNS[:4],
    format_func=lambda x: SENSOR_THRESHOLDS[x]["label"],
)

if selected_sensors:
    trend_tabs = st.tabs([SENSOR_THRESHOLDS[s]["label"] for s in selected_sensors])
    for tab, sensor in zip(trend_tabs, selected_sensors):
        thresholds = SENSOR_THRESHOLDS[sensor]
        with tab:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["timestamp"],
                    y=df[sensor],
                    mode="lines",
                    name=thresholds["label"],
                    line=dict(width=2.5, color=PLOT_COLORS["brand"]),
                    hovertemplate=f"%{{x}}<br>{thresholds['label']}: %{{y:.2f}} {thresholds['unit']}<extra></extra>",
                )
            )
            fig.add_hrect(
                y0=thresholds["min"],
                y1=thresholds["max"],
                fillcolor="rgba(22,163,74,0.10)",
                line_width=0,
                annotation_text="Normal range",
                annotation_position="top left",
            )
            fig.add_hline(y=thresholds["min"], line_dash="dash", line_color="rgba(22,163,74,0.55)", line_width=1)
            fig.add_hline(y=thresholds["max"], line_dash="dash", line_color="rgba(22,163,74,0.55)", line_width=1)
            fig.add_hline(
                y=thresholds["critical_max"],
                line_dash="dot",
                line_color="rgba(220,38,38,0.62)",
                line_width=1,
                annotation_text="Critical",
            )
            fig.update_layout(
                title=f"{thresholds['label']} ({thresholds['unit']})",
                xaxis_title="Time",
                yaxis_title=thresholds["unit"],
                hovermode="x unified",
            )
            st.plotly_chart(polish_chart(fig), use_container_width=True)

st.markdown("---")

col_dist, col_corr = st.columns(2)

with col_dist:
    st.markdown("### Distribution")
    dist_sensor = st.selectbox(
        "Distribution sensor",
        SENSOR_COLUMNS,
        format_func=lambda x: SENSOR_THRESHOLDS[x]["label"],
        key="dist_sensor",
    )
    thresholds = SENSOR_THRESHOLDS[dist_sensor]
    fig_hist = px.histogram(
        df,
        x=dist_sensor,
        nbins=40,
        title=f"{thresholds['label']} Distribution",
        color_discrete_sequence=[PLOT_COLORS["brand"]],
    )
    fig_hist.add_vrect(
        x0=thresholds["min"],
        x1=thresholds["max"],
        fillcolor="rgba(22,163,74,0.10)",
        line_width=0,
        annotation_text="Normal range",
    )
    st.plotly_chart(polish_chart(fig_hist, height=390), use_container_width=True)

with col_corr:
    st.markdown("### Sensor Correlation")
    corr = df[SENSOR_COLUMNS].corr()
    labels = [SENSOR_THRESHOLDS[c]["label"] for c in SENSOR_COLUMNS]
    fig_corr = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale="RdBu_r",
            zmid=0,
            text=corr.values.round(2),
            texttemplate="%{text}",
            textfont={"size": 9},
            colorbar=dict(len=0.78),
        )
    )
    fig_corr.update_layout(title="Correlation Matrix", xaxis={"tickangle": -45})
    st.plotly_chart(polish_chart(fig_corr, height=390), use_container_width=True)

st.markdown("---")
st.markdown("### Data Quality")

missing_pct = df[SENSOR_COLUMNS].isnull().sum() / len(df) * 100
missing_df = pd.DataFrame(
    {
        "Sensor": [SENSOR_THRESHOLDS[c]["label"] for c in SENSOR_COLUMNS],
        "Missing %": [missing_pct[c] for c in SENSOR_COLUMNS],
    }
)

fig_missing = px.bar(
    missing_df,
    x="Sensor",
    y="Missing %",
    title="Missing Values by Sensor",
    color="Missing %",
    color_continuous_scale=["#16a34a", "#d97706", "#dc2626"],
)
st.plotly_chart(polish_chart(fig_missing, height=320), use_container_width=True)

st.markdown("#### Statistical Summary")
desc = df[SENSOR_COLUMNS].describe().T.round(2)
desc.index = [SENSOR_THRESHOLDS[c]["label"] for c in desc.index]
st.dataframe(desc, use_container_width=True)
