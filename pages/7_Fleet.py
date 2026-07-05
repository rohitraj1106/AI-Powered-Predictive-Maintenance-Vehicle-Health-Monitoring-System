"""
Fleet Analytics page - fleet-wide health overview and statistics.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db as database
from health_score import calculate_health_score
from ui import setup_page, render_page_header, render_metric_cards


def polish_chart(fig, height: int = 350):
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter"),
        margin=dict(t=44, b=34, l=48, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    return fig


user_id, _vehicle_id = setup_page("Fleet Analytics | Vehicle Health", "VH", require_vehicle=False)

render_page_header(
    "Fleet Analytics",
    "Compare fleet health, active risk, prediction trends, and model readiness.",
    eyebrow="Fleet",
)

vehicles = database.get_vehicles_for_user(user_id)

if not vehicles:
    st.info("No vehicles registered. Add vehicles from the Home page.")
    st.page_link("app.py", label="Manage Vehicles")
    st.stop()

fleet_data = []
for vehicle in vehicles:
    df = database.get_sensor_readings(vehicle.id, user_id)
    latest_pred = database.get_latest_prediction(vehicle.id, user_id)

    if not df.empty:
        latest_row = df.iloc[-1].to_dict()
        failure_prob = latest_pred.failure_prob if latest_pred else None
        health = calculate_health_score(latest_row, failure_prob)
    else:
        health = {"score": None, "band_name": "No Data", "band_color": "#6b7280"}

    fleet_data.append(
        {
            "vehicle": vehicle,
            "vehicle_id": vehicle.vehicle_id_display,
            "model": vehicle.model or "Unknown",
            "health": health,
            "score": health["score"],
            "band": health["band_name"],
            "prediction": latest_pred,
            "has_data": not df.empty,
        }
    )

vehicles_with_scores = [item for item in fleet_data if item["score"] is not None]
avg_score = np.mean([item["score"] for item in vehicles_with_scores]) if vehicles_with_scores else 0
healthy_count = sum(1 for item in vehicles_with_scores if item["score"] and item["score"] >= 80)
at_risk_count = sum(1 for item in vehicles_with_scores if item["score"] and 60 <= item["score"] < 80)
critical_count = sum(1 for item in vehicles_with_scores if item["score"] and item["score"] < 60)

avg_color = "#16a34a" if avg_score >= 80 else "#d97706" if avg_score >= 60 else "#dc2626"
render_metric_cards(
    [
        (str(len(vehicles)), "Total Vehicles", None, "Registered fleet"),
        (f"{avg_score:.0f}", "Average Health", avg_color, "Across vehicles with data"),
        (str(healthy_count), "Healthy", "#16a34a", "Score >= 80"),
        (str(at_risk_count), "At Risk", "#d97706", "Score 60-79"),
        (str(critical_count), "Critical", "#dc2626", "Score < 60"),
    ]
)

st.markdown("---")

col_pie, col_bar = st.columns(2)

with col_pie:
    st.markdown("### Health Status Distribution")
    if vehicles_with_scores:
        status_counts = {
            "Healthy": healthy_count,
            "At Risk": at_risk_count,
            "Critical": critical_count,
        }
        fig_pie = px.pie(
            values=list(status_counts.values()),
            names=list(status_counts.keys()),
            color_discrete_sequence=["#16a34a", "#d97706", "#dc2626"],
            hole=0.45,
        )
        fig_pie.update_layout(
            height=350,
            margin=dict(t=20, b=20),
            font=dict(family="Inter"),
            legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("No health data available yet.")

with col_bar:
    st.markdown("### Vehicle Health Scores")
    if vehicles_with_scores:
        bar_df = pd.DataFrame(
            [
                {
                    "Vehicle": item["vehicle_id"],
                    "Score": item["score"],
                    "Status": item["band"],
                }
                for item in vehicles_with_scores
            ]
        ).sort_values("Score", ascending=True)

        colors = ["#16a34a" if score >= 80 else "#d97706" if score >= 60 else "#dc2626" for score in bar_df["Score"]]
        fig_bar = go.Figure(
            go.Bar(
                x=bar_df["Score"],
                y=bar_df["Vehicle"],
                orientation="h",
                marker_color=colors,
                text=bar_df["Score"].apply(lambda value: f"{value:.0f}"),
                textposition="outside",
            )
        )
        fig_bar.update_layout(xaxis_range=[0, 105], xaxis_title="Health Score")
        st.plotly_chart(polish_chart(fig_bar), use_container_width=True)
    else:
        st.info("No health data available yet.")

st.markdown("---")
st.markdown("### Failure Prediction Trends")

all_predictions = database.get_all_predictions_for_user(user_id)
if all_predictions:
    pred_df = pd.DataFrame(
        [
            {
                "Date": prediction.predicted_at,
                "Failure Probability": prediction.failure_prob,
                "Health Score": prediction.health_score,
                "Prediction": prediction.prediction,
            }
            for prediction in all_predictions
            if prediction.predicted_at
        ]
    )

    if not pred_df.empty:
        fig_trend = px.line(
            pred_df.sort_values("Date"),
            x="Date",
            y="Failure Probability",
            title="Fleet Failure Probability Over Time",
            color_discrete_sequence=["#dc2626"],
        )
        fig_trend.add_hline(y=0.4, line_dash="dash", line_color="#d97706", annotation_text="Warning")
        fig_trend.add_hline(y=0.7, line_dash="dash", line_color="#dc2626", annotation_text="Critical")
        st.plotly_chart(polish_chart(fig_trend), use_container_width=True)
else:
    st.info("No predictions made yet.")

st.markdown("### Common Issues and Active Alerts")
all_alerts = database.get_active_alerts(user_id)
if all_alerts:
    alert_types = pd.Series([alert.alert_type for alert in all_alerts]).value_counts()
    fig_issues = px.bar(
        x=alert_types.values,
        y=alert_types.index,
        orientation="h",
        title="Most Frequent Alert Types",
        color=alert_types.values,
        color_continuous_scale=["#d97706", "#dc2626"],
    )
    fig_issues.update_layout(xaxis_title="Count", yaxis_title="Alert Type", showlegend=False)
    st.plotly_chart(polish_chart(fig_issues, height=300), use_container_width=True)
else:
    st.success("No active alerts across the fleet.")

st.markdown("### Best Model Performance")
best_model = database.get_best_model(user_id)
if best_model:
    render_metric_cards(
        [
            (best_model.model_name, "Model", None, "Promoted classifier"),
            (f"{best_model.accuracy:.4f}" if best_model.accuracy else "N/A", "Accuracy", None, None),
            (f"{best_model.f1:.4f}" if best_model.f1 else "N/A", "F1 Score", None, None),
            (f"{best_model.roc_auc:.4f}" if best_model.roc_auc else "N/A", "ROC-AUC", None, None),
            (best_model.trained_at.strftime("%Y-%m-%d") if best_model.trained_at else "N/A", "Trained", None, None),
        ]
    )
else:
    st.info("No models trained yet.")

st.markdown("---")
st.markdown("### Fleet Details")

table_data = []
for item in fleet_data:
    vehicle = item["vehicle"]
    table_data.append(
        {
            "Vehicle ID": item["vehicle_id"],
            "Model": item["model"],
            "Year": vehicle.manufacturing_year or "N/A",
            "Health Score": f"{item['score']:.0f}" if item["score"] is not None else "No Data",
            "Status": item["band"],
            "Last Prediction": item["prediction"].prediction if item["prediction"] else "None",
        }
    )
st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
