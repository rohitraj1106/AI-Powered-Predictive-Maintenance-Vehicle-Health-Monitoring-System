"""
Reports page - generate and download PDF vehicle health reports.
"""

import json

import streamlit as st

import db as database
from health_score import calculate_health_score
from recommendations import get_recommendations
from reports import generate_pdf
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards


user_id, vehicle_id = setup_page("Reports | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Report Generation",
    "Create a downloadable vehicle health report with score, prediction, recommendations, and model context.",
    eyebrow="Reports",
)
render_vehicle_banner(vehicle_id, user_id)

vehicle = database.get_vehicle_by_id(vehicle_id, user_id)
if not vehicle:
    st.error("Vehicle not found.")
    st.stop()

df = database.get_sensor_readings(vehicle_id, user_id)
latest_pred = database.get_latest_prediction(vehicle_id, user_id)
best_model = database.get_best_model(user_id)
trained_models = database.get_all_trained_models(user_id)

vehicle_info = {
    "vehicle_id_display": vehicle.vehicle_id_display,
    "model": vehicle.model,
    "manufacturing_year": vehicle.manufacturing_year,
    "engine_type": vehicle.engine_type,
    "mileage": vehicle.mileage,
    "last_service_date": str(vehicle.last_service_date) if vehicle.last_service_date else None,
}

if not df.empty:
    latest_row = df.iloc[-1].to_dict()
    failure_prob = latest_pred.failure_prob if latest_pred else None
    health_data = calculate_health_score(latest_row, failure_prob)
else:
    latest_row = {}
    health_data = {
        "score": 0,
        "band_name": "No Data",
        "band_color": "#6b7280",
        "avg_sensor_health": 0,
        "model_score": None,
        "breakdown": {"formula": "No sensor data available"},
        "sensor_scores": {},
    }

prediction = None
if latest_pred:
    prediction = {
        "prediction_class": latest_pred.prediction,
        "failure_prob": latest_pred.failure_prob,
        "confidence": max(latest_pred.failure_prob, 1 - latest_pred.failure_prob),
        "feature_importances": json.loads(latest_pred.top_features) if latest_pred.top_features else [],
    }

recs = []
if latest_pred:
    recs = get_recommendations(
        failure_prob=latest_pred.failure_prob,
        sensor_data=latest_row,
        vehicle_info=vehicle_info,
    )

model_summary = None
if trained_models:
    model_summary = {
        "best_model": best_model.model_name if best_model else "None",
        "results": [
            {
                "name": model.model_name,
                "metrics": {
                    "accuracy": model.accuracy,
                    "precision": model.precision_score,
                    "recall": model.recall,
                    "f1": model.f1,
                    "roc_auc": model.roc_auc,
                },
            }
            for model in trained_models
        ],
    }

st.markdown("### Report Preview")
render_metric_cards(
    [
        (f"{health_data['score']:.0f}/100", "Health Score", health_data["band_color"], health_data["band_name"]),
        (prediction["prediction_class"] if prediction else "Not Available", "Prediction", None, "Latest model result"),
        (str(len(recs)), "Recommendations", "#d97706" if recs else "#16a34a", "Action items"),
        (str(len(trained_models)), "Models", None, "Included in summary"),
    ]
)

col1, col2 = st.columns(2)
with col1:
    st.markdown("#### Vehicle Summary")
    st.markdown(f"**Vehicle:** {vehicle.vehicle_id_display} ({vehicle.model or 'N/A'})")
    st.markdown(f"**Engine:** {vehicle.engine_type or 'N/A'}")
    st.markdown(f"**Mileage:** {vehicle.mileage:,.0f} km" if vehicle.mileage else "**Mileage:** N/A")
    if prediction:
        st.markdown(f"**Failure risk:** {prediction['failure_prob']:.1%}")
    else:
        st.markdown("**Failure risk:** Not available")

with col2:
    st.markdown("#### Included Sections")
    checklist = [
        ("Vehicle details", True),
        ("Health score and gauge", not df.empty),
        ("Failure prediction", bool(prediction)),
        ("Maintenance recommendations", bool(recs)),
        ("Model performance summary", bool(model_summary)),
    ]
    for label, available in checklist:
        status_class = "status-healthy" if available else "status-warning"
        status_text = "Ready" if available else "Missing"
        st.markdown(
            f'<span class="status-pill {status_class}">{status_text}</span> {label}',
            unsafe_allow_html=True,
        )

st.markdown("---")

if st.button("Generate PDF report", type="primary", use_container_width=True):
    with st.spinner("Generating PDF report..."):
        try:
            pdf_bytes = generate_pdf(
                vehicle_info=vehicle_info,
                health_data=health_data,
                prediction=prediction,
                recommendations=recs,
                sensor_data=latest_row,
                model_summary=model_summary,
            )

            st.success("Report generated successfully.")
            st.download_button(
                label="Download PDF report",
                data=pdf_bytes,
                file_name=f"vehicle_report_{vehicle.vehicle_id_display}_{health_data['band_name'].lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        except Exception as e:
            st.error(f"Failed to generate report: {e}")
