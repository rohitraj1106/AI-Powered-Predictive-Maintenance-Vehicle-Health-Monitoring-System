"""
Predictions page - run failure predictions with explainability.
"""

import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db as database
from explainability import explain_prediction
from health_score import calculate_health_score
from ml_models import get_sensor_deviations, predict
from preprocessing import get_feature_columns
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards


def polish_chart(fig, height: int = 320):
    fig.update_layout(
        height=height,
        template="plotly_white",
        font=dict(family="Inter"),
        margin=dict(t=42, b=30, l=42, r=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148, 163, 184, 0.22)")
    return fig


user_id, vehicle_id = setup_page("Predictions | Vehicle Health", "VH", require_vehicle=True)

if st.session_state.get("_prediction_vehicle") != vehicle_id:
    for key in ["prediction_result", "health_result", "deviations", "shap_result"]:
        st.session_state.pop(key, None)
    st.session_state["_prediction_vehicle"] = vehicle_id

render_page_header(
    "Failure Risk Prediction",
    "Run the promoted model on recent readings and inspect the drivers behind the risk score.",
    eyebrow="Prediction",
)
render_vehicle_banner(vehicle_id, user_id)

best_model = database.get_best_model(user_id)
if not best_model:
    st.warning("No trained model found. Train models before running predictions.")
    st.page_link("pages/3_ML_Training.py", label="Go to ML Training")
    st.stop()

st.markdown(
    f"""
<div class="success-banner">
    Using best model: {best_model.model_name} | F1: {best_model.f1:.4f}
</div>
""",
    unsafe_allow_html=True,
)

df = database.get_sensor_readings(vehicle_id, user_id)
if df.empty:
    st.info("No sensor data is available. Upload data first.")
    st.page_link("pages/2_Upload.py", label="Go to Upload Data")
    st.stop()

st.markdown("### Prediction Input")
pred_mode = st.radio(
    "Prediction scope",
    ["Latest readings (last 10 rows)", "All uploaded data (averaged)", "Custom latest range"],
    horizontal=True,
)

if pred_mode == "Latest readings (last 10 rows)":
    pred_df = df.tail(10)
elif pred_mode == "All uploaded data (averaged)":
    pred_df = df
else:
    n_rows = st.slider("Number of latest rows", 5, min(100, len(df)), min(20, len(df)))
    pred_df = df.tail(n_rows)

render_metric_cards(
    [
        (f"{len(pred_df):,}", "Rows Used", None, "Prediction sample"),
        (pred_df["timestamp"].max().strftime("%Y-%m-%d") if "timestamp" in pred_df else "N/A", "Latest Row", None, "Data recency"),
        (str(len(get_feature_columns(pred_df))), "Features", None, "Model inputs"),
    ]
)

if st.button("Run prediction", type="primary", use_container_width=True):
    with st.spinner("Running prediction..."):
        try:
            feature_cols = get_feature_columns(pred_df)
            result = predict(
                model_path=best_model.model_path,
                scaler_path=best_model.scaler_path,
                input_df=pred_df.copy(),
                feature_columns=feature_cols,
            )

            latest_row = pred_df.iloc[-1]
            health = calculate_health_score(latest_row.to_dict(), result["failure_prob"])
            deviations = get_sensor_deviations(latest_row)

            shap_result = None
            try:
                model = joblib.load(best_model.model_path)
                scaler = joblib.load(best_model.scaler_path)
                x_input = scaler.transform(pred_df[feature_cols].fillna(0).values)
                shap_result = explain_prediction(model, x_input, feature_cols, best_model.model_name)
            except Exception as e:
                st.caption(f"SHAP explanation unavailable: {e}")

            database.save_prediction(
                user_id=user_id,
                vehicle_id=vehicle_id,
                model_id=best_model.id,
                prediction=result["prediction_class"],
                failure_prob=result["failure_prob"],
                health_score=health["score"],
                top_features=json.dumps(result["feature_importances"][:5]),
            )

            st.session_state["prediction_result"] = result
            st.session_state["health_result"] = health
            st.session_state["deviations"] = deviations
            st.session_state["shap_result"] = shap_result
            st.success("Prediction complete.")

        except Exception as e:
            st.error(f"Prediction failed: {e}")

if "prediction_result" in st.session_state:
    result = st.session_state["prediction_result"]
    health = st.session_state["health_result"]
    deviations = st.session_state["deviations"]
    shap_result = st.session_state.get("shap_result")

    st.markdown("---")
    st.markdown(
        f"""
    <div class="prediction-banner" style="background:{result['prediction_color']}10;border-color:{result['prediction_color']};">
        <div class="icon" style="color:{result['prediction_color']};">{result['prediction_icon']}</div>
        <h2 style="color:{result['prediction_color']};">{result['prediction_class']}</h2>
        <p class="stats">Failure probability: <b>{result['failure_prob']:.1%}</b> | Confidence: <b>{result['confidence']:.1%}</b></p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    col_health, col_prob = st.columns(2)

    with col_health:
        st.markdown("### Health Score")
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=health["score"],
                number={"suffix": "/100", "font": {"size": 30, "color": health["band_color"]}},
                gauge={
                    "axis": {"range": [0, 100], "dtick": 20},
                    "bar": {"color": health["band_color"], "thickness": 0.28},
                    "steps": [
                        {"range": [0, 60], "color": "rgba(220,38,38,0.14)"},
                        {"range": [60, 80], "color": "rgba(217,119,6,0.15)"},
                        {"range": [80, 95], "color": "rgba(37,99,235,0.12)"},
                        {"range": [95, 100], "color": "rgba(22,163,74,0.12)"},
                    ],
                },
                title={"text": f"<b>{health['band_name']}</b>", "font": {"size": 14, "color": health["band_color"]}},
            )
        )
        fig_gauge.update_layout(height=260, margin=dict(t=30, b=10, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_prob:
        st.markdown("### Failure Probability")
        fig_prob = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["failure_prob"] * 100,
                number={"suffix": "%", "font": {"size": 30}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": result["prediction_color"]},
                    "steps": [
                        {"range": [0, 40], "color": "rgba(22,163,74,0.12)"},
                        {"range": [40, 70], "color": "rgba(217,119,6,0.15)"},
                        {"range": [70, 100], "color": "rgba(220,38,38,0.14)"},
                    ],
                },
                title={"text": "Failure Risk", "font": {"size": 14}},
            )
        )
        fig_prob.update_layout(height=260, margin=dict(t=30, b=10, l=20, r=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_prob, use_container_width=True)

    st.markdown("---")
    st.markdown("### Sensor Status at Prediction Time")
    abnormal = [d for d in deviations if d["status"] != "Normal"]
    normal = [d for d in deviations if d["status"] == "Normal"]

    if abnormal:
        st.markdown("**Out-of-range sensors**")
        for item in abnormal:
            color = "#dc2626" if item["deviation_pct"] > 50 else "#d97706"
            st.markdown(
                f"""
            <div class="deviation-card" style="background:{color}10;border-left:4px solid {color};">
                <b>{item['label']}</b>: {item['value']:.1f} {item['unit']}
                ({item['status']} - {item['deviation_pct']:.0f}% outside {item['normal_range']} {item['unit']})
            </div>
            """,
                unsafe_allow_html=True,
            )
    else:
        st.success("All sensors are within normal range at the prediction timestamp.")

    if normal:
        with st.expander(f"Normal sensors ({len(normal)})"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Sensor": item["label"],
                            "Value": f"{item['value']:.1f} {item['unit']}",
                            "Normal Range": f"{item['normal_range']} {item['unit']}",
                        }
                        for item in normal
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("---")
    st.markdown("### Explainable AI")

    if shap_result and shap_result.get("top_features"):
        st.caption(f"Method: {shap_result['method']}")
        for i, feat in enumerate(shap_result["top_features"]):
            rank = i + 1
            st.markdown(f"**{rank}.** {feat['description']}")

        feat_df = pd.DataFrame(shap_result["top_features"])
        fig_feat = px.bar(
            feat_df,
            x="contribution_pct",
            y="feature",
            orientation="h",
            title="Feature Contribution to Prediction",
            color="contribution_pct",
            color_continuous_scale=["#155e75", "#f97316", "#dc2626"],
        )
        fig_feat.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(polish_chart(fig_feat), use_container_width=True)
    elif result.get("feature_importances"):
        st.caption("Using model-native feature importances.")
        feat_df = pd.DataFrame(result["feature_importances"][:5])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)
    else:
        st.info("Feature importance data is not available for this model.")

st.markdown("---")
st.markdown("### Prediction History")

predictions = database.get_predictions_for_vehicle(vehicle_id, user_id)
if predictions:
    hist_data = [
        {
            "Date": p.predicted_at.strftime("%Y-%m-%d %H:%M") if p.predicted_at else "N/A",
            "Prediction": p.prediction,
            "Failure Probability": f"{p.failure_prob:.1%}" if p.failure_prob is not None else "N/A",
            "Health Score": f"{p.health_score:.1f}" if p.health_score is not None else "N/A",
        }
        for p in predictions[:10]
    ]
    st.dataframe(pd.DataFrame(hist_data), use_container_width=True, hide_index=True)
else:
    st.info("No predictions made yet.")
