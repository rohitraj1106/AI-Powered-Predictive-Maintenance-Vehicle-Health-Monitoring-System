"""
ML Training page - train, compare, and evaluate predictive models.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db as database
from ml_models import train_models, validate_training_data
from preprocessing import get_feature_columns
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards


def polish_chart(fig, height: int = 400):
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


user_id, vehicle_id = setup_page("ML Training | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Model Training Lab",
    "Train classifiers, compare performance, and promote the best model for failure prediction.",
    eyebrow="Machine Learning",
)
render_vehicle_banner(vehicle_id, user_id)

df = database.get_sensor_readings(vehicle_id, user_id)

if df.empty:
    st.info("No sensor data is available. Upload data before training models.")
    st.page_link("pages/2_Upload.py", label="Go to Upload Data")
    st.stop()

is_valid, validation_msg = validate_training_data(df)
label_counts = df["failure_label"].value_counts() if "failure_label" in df.columns else pd.Series(dtype=int)
n_features = len(get_feature_columns(df))

st.markdown("### Training Dataset")
render_metric_cards(
    [
        (f"{len(df):,}", "Rows", None, "Available readings"),
        (str(n_features), "Features", None, "Engineered inputs"),
        (str(label_counts.get(0, 0)), "Normal Labels", "#16a34a", "Class 0"),
        (str(label_counts.get(1, 0)), "Failure Labels", "#dc2626", "Class 1"),
    ]
)

has_user_labels = "failure_label" in df.columns and df["failure_label"].nunique() > 1
if has_user_labels:
    st.info("Label mode: using available failure labels from the data.")
else:
    st.warning("Label mode: synthetic labels generated from threshold rules.")

if not is_valid:
    st.error(validation_msg)
    st.stop()

st.success(validation_msg)
st.markdown("---")

st.markdown("### Training Configuration")
available_models = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost", "SVM"]
selected_models = st.multiselect(
    "Select models to train",
    available_models,
    default=["Logistic Regression", "Random Forest", "XGBoost"],
    help="Choose the candidate models to train and compare.",
)

if not selected_models:
    st.warning("Select at least one model.")
    st.stop()

if st.button("Train models", type="primary", use_container_width=True):
    with st.spinner("Training models..."):
        progress = st.progress(0)
        results = train_models(
            df=df,
            user_id=user_id,
            vehicle_id=vehicle_id,
            model_names=selected_models,
        )
        progress.progress(70)

        database.clear_best_model_flags(user_id)
        for result in results["results"]:
            if result.get("metrics"):
                database.save_trained_model(
                    user_id=user_id,
                    vehicle_id=vehicle_id,
                    model_name=result["name"],
                    model_path=result.get("model_path", ""),
                    scaler_path=results.get("scaler_path", ""),
                    metrics=result["metrics"],
                    is_best=result["name"] == results["best_model"],
                )

        progress.progress(100)

    st.session_state["training_results"] = results
    st.success("Training complete.")

if "training_results" in st.session_state:
    results = st.session_state["training_results"]
    valid_results = [r for r in results["results"] if r.get("metrics")]

    st.markdown("---")
    st.markdown("### Model Comparison")

    if results["best_model"]:
        st.markdown(
            f"""
        <div class="success-banner">
            Best model selected: {results['best_model']}. {results['best_reason']}
        </div>
        """,
            unsafe_allow_html=True,
        )

    if valid_results:
        metrics_data = []
        for result in valid_results:
            metrics = result["metrics"]
            metrics_data.append(
                {
                    "Model": f"{result['name']} (best)" if result["name"] == results["best_model"] else result["name"],
                    "Accuracy": f"{metrics['accuracy']:.4f}",
                    "Precision": f"{metrics['precision']:.4f}",
                    "Recall": f"{metrics['recall']:.4f}",
                    "F1 Score": f"{metrics['f1']:.4f}",
                    "ROC-AUC": f"{metrics['roc_auc']:.4f}" if metrics.get("roc_auc") else "N/A",
                }
            )
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

    tab_bar, tab_roc, tab_cm = st.tabs(["Metrics", "ROC Curves", "Confusion Matrices"])

    with tab_bar:
        bar_data = []
        for result in valid_results:
            metrics = result["metrics"]
            for metric_name in ["accuracy", "precision", "recall", "f1"]:
                bar_data.append(
                    {
                        "Model": result["name"],
                        "Metric": metric_name.replace("_", " ").title(),
                        "Value": metrics.get(metric_name, 0),
                    }
                )
        if bar_data:
            fig_bar = px.bar(
                pd.DataFrame(bar_data),
                x="Model",
                y="Value",
                color="Metric",
                barmode="group",
                title="Performance by Model",
                color_discrete_sequence=["#155e75", "#f97316", "#16a34a", "#2563eb"],
            )
            st.plotly_chart(polish_chart(fig_bar), use_container_width=True)

    with tab_roc:
        fig_roc = go.Figure()
        colors = ["#155e75", "#f97316", "#16a34a", "#dc2626", "#2563eb"]
        for i, result in enumerate(valid_results):
            if result.get("roc_data"):
                fig_roc.add_trace(
                    go.Scatter(
                        x=result["roc_data"]["fpr"],
                        y=result["roc_data"]["tpr"],
                        mode="lines",
                        name=f"{result['name']} (AUC={result['metrics'].get('roc_auc', 0):.3f})",
                        line=dict(width=2.5, color=colors[i % len(colors)]),
                    )
                )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random baseline",
                line=dict(dash="dash", color="#94a3b8"),
            )
        )
        fig_roc.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(polish_chart(fig_roc, height=450), use_container_width=True)

    with tab_cm:
        for result in valid_results:
            if result.get("confusion_matrix"):
                cm = np.array(result["confusion_matrix"])
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    labels=dict(x="Predicted", y="Actual"),
                    x=["Normal", "Failure"],
                    y=["Normal", "Failure"],
                    color_continuous_scale="Blues",
                    title=f"Confusion Matrix - {result['name']}",
                )
                st.plotly_chart(polish_chart(fig_cm, height=350), use_container_width=True)

    error_results = [r for r in results["results"] if r.get("error")]
    if error_results:
        st.markdown("### Training Errors")
        for result in error_results:
            st.error(f"{result['name']}: {result['error']}")

st.markdown("---")
st.markdown("### Saved Models")

saved_models = database.get_all_trained_models(user_id)
if saved_models:
    for model in saved_models:
        best_badge = " (best)" if model.is_best else ""
        title = f"{model.model_name}{best_badge} - {model.trained_at.strftime('%Y-%m-%d %H:%M') if model.trained_at else 'N/A'}"
        with st.expander(title):
            render_metric_cards(
                [
                    (f"{model.accuracy:.4f}" if model.accuracy else "N/A", "Accuracy", None, None),
                    (f"{model.precision_score:.4f}" if model.precision_score else "N/A", "Precision", None, None),
                    (f"{model.recall:.4f}" if model.recall else "N/A", "Recall", None, None),
                    (f"{model.f1:.4f}" if model.f1 else "N/A", "F1", None, None),
                    (f"{model.roc_auc:.4f}" if model.roc_auc else "N/A", "ROC-AUC", None, None),
                ]
            )
else:
    st.info("No models trained yet.")
