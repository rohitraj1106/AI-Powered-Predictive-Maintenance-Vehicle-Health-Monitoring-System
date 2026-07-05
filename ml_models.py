"""
ML training, evaluation, model persistence, and prediction.
Supports: Logistic Regression, Decision Tree, Random Forest, XGBoost, SVM.
"""

import os
import json
import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)
from xgboost import XGBClassifier

from config import ML_CONFIG, MODEL_PARAMS
from preprocessing import get_feature_columns

# Ensure models directory exists
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def _get_model_instances() -> dict:
    """Create fresh model instances with configured hyperparameters."""
    return {
        "Logistic Regression": LogisticRegression(**MODEL_PARAMS["LogisticRegression"]),
        "Decision Tree": DecisionTreeClassifier(**MODEL_PARAMS["DecisionTree"]),
        "Random Forest": RandomForestClassifier(**MODEL_PARAMS["RandomForest"]),
        "XGBoost": XGBClassifier(**MODEL_PARAMS["XGBoost"]),
        "SVM": SVC(**MODEL_PARAMS["SVM"]),
    }


def validate_training_data(df: pd.DataFrame, target_col: str = "failure_label") -> tuple[bool, str]:
    """
    Validate that data is suitable for ML training.
    Returns (is_valid, message).
    """
    min_rows = ML_CONFIG["min_rows_for_training"]

    if len(df) < min_rows:
        return False, (f"Insufficient data: {len(df)} rows found, minimum {min_rows} required. "
                       "Upload more sensor data to enable model training.")

    if target_col not in df.columns:
        return False, f"Target column `{target_col}` not found in the data."

    unique_labels = df[target_col].dropna().unique()
    if len(unique_labels) < 2:
        return False, (f"Only one class found in `{target_col}` (value: {unique_labels}). "
                       "Both normal (0) and failure (1) samples are needed for training.")

    return True, "Data is ready for training."


def train_models(df: pd.DataFrame, user_id: int, vehicle_id: int,
                 target_col: str = "failure_label",
                 model_names: list[str] | None = None) -> dict:
    """
    Train multiple classifiers and evaluate them.

    Args:
        df: Preprocessed DataFrame with features and target.
        user_id: User ID for scoping model persistence.
        vehicle_id: Vehicle ID for model scoping.
        target_col: Name of the target column.
        model_names: Optional list of model names to train. If None, trains all.

    Returns:
        Dict with keys:
        - "results": list of dicts with model name, metrics, confusion matrix
        - "best_model": name of the best model
        - "best_reason": explanation of why it was chosen
        - "scaler_path": path to the saved scaler
        - "feature_columns": list of feature columns used
    """
    # Prepare features
    feature_cols = get_feature_columns(df)

    # Drop rows with NaN in features or target
    train_df = df[feature_cols + [target_col]].dropna()

    X = train_df[feature_cols].values
    y = train_df[target_col].values.astype(int)

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=ML_CONFIG["test_size"],
        random_state=ML_CONFIG["random_state"],
        stratify=y,
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save scaler
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{user_id}_{timestamp}.pkl")
    joblib.dump(scaler, scaler_path)

    # Get models to train
    all_models = _get_model_instances()
    if model_names:
        models = {name: all_models[name] for name in model_names if name in all_models}
    else:
        models = all_models

    # Check for class imbalance
    minority_ratio = min(np.bincount(y)) / len(y)
    use_roc_for_selection = minority_ratio < ML_CONFIG["imbalance_threshold"]
    selection_metric = "roc_auc" if use_roc_for_selection else "f1"

    results = []
    for name, model in models.items():
        try:
            # Train
            model.fit(X_train_scaled, y_train)

            # Predict
            y_pred = model.predict(X_test_scaled)
            y_prob = None
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test_scaled)[:, 1]

            # Metrics
            metrics = {
                "accuracy": round(accuracy_score(y_test, y_pred), 4),
                "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "roc_auc": round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
            }

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            # ROC curve data
            roc_data = None
            if y_prob is not None:
                fpr, tpr, thresholds = roc_curve(y_test, y_prob)
                roc_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

            # Save model
            model_path = os.path.join(MODELS_DIR, f"{name.replace(' ', '_')}_{user_id}_{timestamp}.pkl")
            joblib.dump(model, model_path)

            results.append({
                "name": name,
                "metrics": metrics,
                "confusion_matrix": cm.tolist(),
                "roc_data": roc_data,
                "model_path": model_path,
            })
        except Exception as e:
            results.append({
                "name": name,
                "error": str(e),
                "metrics": None,
            })

    # Determine best model
    valid_results = [r for r in results if r.get("metrics")]
    if not valid_results:
        return {
            "results": results,
            "best_model": None,
            "best_reason": "No models trained successfully.",
            "scaler_path": scaler_path,
            "feature_columns": feature_cols,
        }

    best = max(valid_results, key=lambda r: r["metrics"].get(selection_metric, 0) or 0)
    best_name = best["name"]
    best_metric_val = best["metrics"][selection_metric]

    if use_roc_for_selection:
        reason = (f"**{best_name}** selected as best model based on **ROC-AUC = {best_metric_val:.4f}** "
                  f"(class imbalance detected - minority class is {minority_ratio:.1%} of data, "
                  "so ROC-AUC is preferred over F1)")
    else:
        reason = (f"**{best_name}** selected as best model based on **F1 Score = {best_metric_val:.4f}** "
                  f"(balanced classes - minority class is {minority_ratio:.1%} of data)")

    return {
        "results": results,
        "best_model": best_name,
        "best_reason": reason,
        "scaler_path": scaler_path,
        "feature_columns": feature_cols,
        "selection_metric": selection_metric,
    }


def predict(model_path: str, scaler_path: str, input_df: pd.DataFrame,
            feature_columns: list[str]) -> dict:
    """
    Make a prediction using a saved model.

    Args:
        model_path: Path to the saved model.
        scaler_path: Path to the saved scaler.
        input_df: DataFrame with the same feature columns used during training.
        feature_columns: List of feature column names.

    Returns:
        Dict with: prediction_class, failure_prob, confidence, feature_importances
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Ensure we have all required feature columns
    available_features = [col for col in feature_columns if col in input_df.columns]
    missing_features = set(feature_columns) - set(available_features)

    if missing_features:
        # Fill missing with 0 (they'll be scaled anyway)
        for col in missing_features:
            input_df[col] = 0

    X = input_df[feature_columns].values
    X_scaled = scaler.transform(X)

    # Get prediction and probability
    y_pred = model.predict(X_scaled)

    failure_prob = 0.5  # default
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)
        # Average across all input rows
        avg_prob = probs[:, 1].mean()
        failure_prob = float(avg_prob)
    elif hasattr(model, "decision_function"):
        # SVM fallback: map decision function to probability-like score.
        decision = model.decision_function(X_scaled).mean()
        failure_prob = float(1 / (1 + np.exp(-decision)))

    # Determine class
    from utils import get_failure_class
    failure_class = get_failure_class(failure_prob)

    # Get feature importances
    importances = _get_feature_importances(model, feature_columns, X_scaled)

    return {
        "prediction_class": failure_class["label"],
        "prediction_icon": failure_class["icon"],
        "prediction_color": failure_class["color"],
        "failure_prob": failure_prob,
        "confidence": max(failure_prob, 1 - failure_prob),
        "feature_importances": importances,
    }


def _get_feature_importances(model, feature_columns: list[str],
                             X_scaled: np.ndarray) -> list[dict]:
    """Extract feature importances from a trained model."""
    importances = []

    if hasattr(model, "feature_importances_"):
        # Tree-based models
        raw_importances = model.feature_importances_
        total = raw_importances.sum()
        for feat, imp in zip(feature_columns, raw_importances):
            importances.append({
                "feature": feat,
                "importance": float(imp),
                "contribution_pct": float(imp / total * 100) if total > 0 else 0,
            })
    elif hasattr(model, "coef_"):
        # Linear models
        raw_importances = np.abs(model.coef_[0])
        total = raw_importances.sum()
        for feat, imp in zip(feature_columns, raw_importances):
            importances.append({
                "feature": feat,
                "importance": float(imp),
                "contribution_pct": float(imp / total * 100) if total > 0 else 0,
            })
    else:
        # Fallback: no importances available.
        return []

    # Sort by importance, return top 10
    importances.sort(key=lambda x: x["importance"], reverse=True)
    return importances[:10]


def get_sensor_deviations(row: pd.Series) -> list[dict]:
    """
    For a single reading row, compute how far each sensor is from its normal range.
    Returns a list sorted by deviation (worst first).
    """
    from config import SENSOR_THRESHOLDS, SENSOR_COLUMNS

    deviations = []
    for col in SENSOR_COLUMNS:
        if col not in row or pd.isna(row[col]):
            continue
        value = row[col]
        thresholds = SENSOR_THRESHOLDS[col]
        normal_min = thresholds["min"]
        normal_max = thresholds["max"]
        normal_range = normal_max - normal_min

        if value < normal_min:
            deviation = (normal_min - value) / normal_range * 100
            status = "Below normal"
        elif value > normal_max:
            deviation = (value - normal_max) / normal_range * 100
            status = "Above normal"
        else:
            deviation = 0
            status = "Normal"

        deviations.append({
            "sensor": col,
            "label": thresholds["label"],
            "value": value,
            "unit": thresholds["unit"],
            "normal_range": f"{normal_min}–{normal_max}",
            "deviation_pct": round(deviation, 1),
            "status": status,
        })

    deviations.sort(key=lambda x: x["deviation_pct"], reverse=True)
    return deviations
