"""
SHAP-based explainability for ML predictions.
Provides feature contribution analysis with plain-language explanations.
"""

import numpy as np
import pandas as pd
from config import SENSOR_THRESHOLDS


def explain_prediction(model, X_input: np.ndarray, feature_names: list[str],
                       model_name: str = "") -> dict:
    """
    Explain a prediction using SHAP or model-native feature importances.

    Args:
        model: Trained sklearn/xgboost model.
        X_input: Scaled input features (2D array).
        feature_names: List of feature column names.
        model_name: Name of the model (for choosing explainer).

    Returns:
        Dict with: shap_values, top_features (with plain-language explanations),
        method (shap or feature_importance).
    """
    try:
        import shap

        # Choose appropriate explainer
        if hasattr(model, "feature_importances_"):
            # Tree-based: use TreeExplainer (fast)
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_input)

            # Handle multi-output (binary classification)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # class 1 (failure)

            method = "SHAP (TreeExplainer)"

        elif hasattr(model, "coef_"):
            # Linear model: use LinearExplainer
            explainer = shap.LinearExplainer(model, X_input)
            shap_values = explainer.shap_values(X_input)
            method = "SHAP (LinearExplainer)"

        else:
            # Fallback: KernelExplainer (slow but universal)
            # Use a small background sample to speed up
            background = shap.sample(X_input, min(50, len(X_input)))
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_input)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            method = "SHAP (KernelExplainer)"

        # Average SHAP values across input rows
        avg_shap = np.abs(shap_values).mean(axis=0) if len(shap_values.shape) > 1 else np.abs(shap_values)

        # Build top features list
        top_features = _build_top_features(avg_shap, feature_names, method="shap")

        return {
            "shap_values": shap_values,
            "top_features": top_features,
            "method": method,
            "feature_names": feature_names,
        }

    except Exception as e:
        # Fallback to model-native feature importances
        return _fallback_explanation(model, feature_names, str(e))


def _fallback_explanation(model, feature_names: list[str],
                          shap_error: str = "") -> dict:
    """Fallback explanation using model-native feature importances."""
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is None:
        return {
            "shap_values": None,
            "top_features": [],
            "method": "No explainability available",
            "feature_names": feature_names,
            "error": shap_error,
        }

    top_features = _build_top_features(importances, feature_names, method="importance")

    return {
        "shap_values": None,
        "top_features": top_features,
        "method": f"Feature Importances (SHAP fallback: {shap_error})" if shap_error else "Feature Importances",
        "feature_names": feature_names,
    }


def _build_top_features(importances: np.ndarray, feature_names: list[str],
                        method: str = "shap", top_n: int = 5) -> list[dict]:
    """Build a sorted list of top contributing features with plain-language descriptions."""
    total = importances.sum()
    if total == 0:
        return []

    features = []
    for feat, imp in zip(feature_names, importances):
        pct = float(imp / total * 100)
        features.append({
            "feature": feat,
            "importance": float(imp),
            "contribution_pct": round(pct, 1),
            "description": _feature_to_plain_language(feat, pct),
        })

    features.sort(key=lambda x: x["importance"], reverse=True)
    return features[:top_n]


def _feature_to_plain_language(feature_name: str, contribution_pct: float) -> str:
    """Convert a feature name + contribution to a plain-language explanation."""
    # Map feature names to readable descriptions
    base_sensor = feature_name.split("_rolling_avg")[0].split("_rate_of_change")[0].split("_anomaly")[0]

    label = SENSOR_THRESHOLDS.get(base_sensor, {}).get("label", feature_name.replace("_", " ").title())

    if "_rolling_avg" in feature_name:
        desc = f"Average {label} trend"
    elif "_rate_of_change" in feature_name:
        desc = f"Rate of change in {label}"
    elif "_anomaly" in feature_name:
        desc = f"{label} anomaly flag"
    else:
        desc = label

    return f"{desc} contributed {contribution_pct:.0f}% to this prediction"
