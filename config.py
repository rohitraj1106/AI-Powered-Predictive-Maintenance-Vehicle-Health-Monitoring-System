"""
Centralized configuration for the Predictive Maintenance system.
All thresholds, weights, sensor ranges, and magic numbers live here.
"""

# ──────────────────────────────────────────────
# Sensor normal operating ranges & thresholds
# ──────────────────────────────────────────────
SENSOR_THRESHOLDS = {
    "engine_temp": {
        "min": 75, "max": 105, "critical_min": 50, "critical_max": 130,
        "unit": "deg C", "label": "Engine Temperature",
    },
    "oil_pressure": {
        "min": 25, "max": 65, "critical_min": 15, "critical_max": 80,
        "unit": "psi", "label": "Oil Pressure",
    },
    "coolant_temp": {
        "min": 75, "max": 105, "critical_min": 50, "critical_max": 125,
        "unit": "deg C", "label": "Coolant Temperature",
    },
    "engine_rpm": {
        "min": 600, "max": 4500, "critical_min": 300, "critical_max": 6000,
        "unit": "RPM", "label": "Engine RPM",
    },
    "vibration": {
        "min": 0.0, "max": 3.0, "critical_min": 0.0, "critical_max": 5.0,
        "unit": "mm/s", "label": "Vibration",
    },
    "fuel_consumption": {
        "min": 5.0, "max": 15.0, "critical_min": 2.0, "critical_max": 25.0,
        "unit": "L/100km", "label": "Fuel Consumption",
    },
    "battery_voltage": {
        "min": 12.4, "max": 14.7, "critical_min": 11.5, "critical_max": 15.5,
        "unit": "V", "label": "Battery Voltage",
    },
    "tire_pressure": {
        "min": 30, "max": 35, "critical_min": 25, "critical_max": 40,
        "unit": "psi", "label": "Tire Pressure",
    },
    "speed": {
        "min": 0, "max": 140, "critical_min": 0, "critical_max": 180,
        "unit": "km/h", "label": "Speed",
    },
    "engine_load": {
        "min": 10, "max": 80, "critical_min": 0, "critical_max": 95,
        "unit": "%", "label": "Engine Load",
    },
}

# Ordered list of sensor columns (used for validation, iteration, etc.)
SENSOR_COLUMNS = list(SENSOR_THRESHOLDS.keys())

# Required columns in uploaded CSV
REQUIRED_COLUMNS = {"timestamp"} | set(SENSOR_COLUMNS)

# Column alias map - common alternative names to canonical names
COLUMN_ALIASES = {
    "engine_temperature": "engine_temp",
    "eng_temp": "engine_temp",
    "coolant_temperature": "coolant_temp",
    "cool_temp": "coolant_temp",
    "rpm": "engine_rpm",
    "eng_rpm": "engine_rpm",
    "vib": "vibration",
    "fuel_cons": "fuel_consumption",
    "fuel": "fuel_consumption",
    "bat_voltage": "battery_voltage",
    "battery_volt": "battery_voltage",
    "battery": "battery_voltage",
    "tire_press": "tire_pressure",
    "tyre_pressure": "tire_pressure",
    "eng_load": "engine_load",
    "load": "engine_load",
    "spd": "speed",
    "vehicle_speed": "speed",
    "ts": "timestamp",
    "time": "timestamp",
    "datetime": "timestamp",
    "date": "timestamp",
}

# ──────────────────────────────────────────────
# Health score configuration
# ──────────────────────────────────────────────
HEALTH_SCORE_WEIGHTS = {
    "sensor_health": 0.4,
    "model_prediction": 0.6,
}

HEALTH_BANDS = {
    "Excellent": {"min": 95, "max": 100, "color": "#00C851"},
    "Good": {"min": 80, "max": 94, "color": "#33B5E5"},
    "Warning": {"min": 60, "max": 79, "color": "#FFBB33"},
    "Critical": {"min": 0, "max": 59, "color": "#FF4444"},
}

# ──────────────────────────────────────────────
# Failure prediction & priority
# ──────────────────────────────────────────────
FAILURE_CLASSES = {
    "healthy": {"label": "Healthy", "max_prob": 0.4, "color": "#16a34a", "icon": "OK"},
    "maintenance": {"label": "Needs Maintenance Soon", "max_prob": 0.7, "color": "#d97706", "icon": "WARN"},
    "high_risk": {"label": "High Risk of Failure", "max_prob": 1.0, "color": "#dc2626", "icon": "RISK"},
}

PRIORITY_THRESHOLDS = {
    "Low": 0.4,      # failure_prob < 0.4
    "Medium": 0.7,   # 0.4 <= failure_prob < 0.7
    "High": 1.0,     # failure_prob >= 0.7
}

# ──────────────────────────────────────────────
# Synthetic labeling rules
# ──────────────────────────────────────────────
# Minimum number of anomalous sensors to trigger failure label
SYNTHETIC_LABEL_MIN_ANOMALIES = 3

# ──────────────────────────────────────────────
# ML configuration
# ──────────────────────────────────────────────
ML_CONFIG = {
    "test_size": 0.2,
    "random_state": 42,
    "min_rows_for_training": 30,
    "imbalance_threshold": 0.2,  # minority class < 20%, use ROC-AUC for selection
}

# Model hyperparameters
MODEL_PARAMS = {
    "LogisticRegression": {"max_iter": 1000, "random_state": 42},
    "DecisionTree": {"max_depth": 10, "random_state": 42},
    "RandomForest": {"n_estimators": 100, "max_depth": 15, "random_state": 42},
    "XGBoost": {
        "n_estimators": 100, "max_depth": 6, "learning_rate": 0.1,
        "random_state": 42, "use_label_encoder": False, "eval_metric": "logloss",
    },
    "SVM": {"probability": True, "kernel": "rbf", "random_state": 42},
}

# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
PREPROCESSING = {
    "missing_value_threshold": 0.3,   # flag if >30% missing
    "outlier_method": "iqr",          # "iqr" or "zscore"
    "iqr_multiplier": 1.5,
    "zscore_threshold": 3.0,
    "rolling_window": 5,
}

# ──────────────────────────────────────────────
# Maintenance recommendations mapping
# ──────────────────────────────────────────────
RECOMMENDATION_RULES = {
    "engine_temp": {
        "condition": "high",
        "action": "Engine service / coolant system inspection",
        "description": "Engine temperature is above safe operating range.",
    },
    "oil_pressure": {
        "condition": "low",
        "action": "Oil change / oil pump inspection",
        "description": "Oil pressure has dropped below safe levels.",
    },
    "coolant_temp": {
        "condition": "high",
        "action": "Coolant refill / radiator inspection",
        "description": "Coolant temperature is elevated, risk of overheating.",
    },
    "battery_voltage": {
        "condition": "low",
        "action": "Battery replacement / alternator check",
        "description": "Battery voltage is low, may fail to start.",
    },
    "vibration": {
        "condition": "high",
        "action": "Brake inspection / wheel alignment / bearing check",
        "description": "Excessive vibration detected in the drivetrain.",
    },
    "tire_pressure": {
        "condition": "low",
        "action": "Tire inflation / tire replacement",
        "description": "Tire pressure is below recommended levels.",
    },
    "fuel_consumption": {
        "condition": "high",
        "action": "Fuel system / injector service",
        "description": "Fuel consumption is abnormally high.",
    },
    "engine_load": {
        "condition": "high",
        "action": "Engine diagnostics / load reduction",
        "description": "Engine is operating under excessive load.",
    },
    "engine_rpm": {
        "condition": "high",
        "action": "Transmission / throttle body inspection",
        "description": "Engine RPM is consistently elevated.",
    },
}

# Priority to recommended service window (days from now)
PRIORITY_SERVICE_WINDOWS = {
    "High": 0,      # ASAP / immediate
    "Medium": 14,   # within 2 weeks
    "Low": 30,      # within 30 days
}

# ──────────────────────────────────────────────
# Alert thresholds (for real-time alerting)
# ──────────────────────────────────────────────
ALERT_RULES = {
    "high_engine_temp": {
        "sensor": "engine_temp",
        "condition": "above",
        "threshold": 115,
        "severity": "High",
        "message": "Engine temperature is critically high ({value} deg C)!",
    },
    "low_battery": {
        "sensor": "battery_voltage",
        "condition": "below",
        "threshold": 12.0,
        "severity": "High",
        "message": "Battery voltage is critically low ({value}V)!",
    },
    "low_oil_pressure": {
        "sensor": "oil_pressure",
        "condition": "below",
        "threshold": 20,
        "severity": "High",
        "message": "Oil pressure dangerously low ({value} psi)!",
    },
    "high_vibration": {
        "sensor": "vibration",
        "condition": "above",
        "threshold": 4.0,
        "severity": "Medium",
        "message": "Abnormal vibration detected ({value} mm/s).",
    },
    "low_tire_pressure": {
        "sensor": "tire_pressure",
        "condition": "below",
        "threshold": 27,
        "severity": "Medium",
        "message": "Tire pressure is low ({value} psi).",
    },
    "high_failure_risk": {
        "sensor": None,
        "condition": "failure_prob_above",
        "threshold": 0.7,
        "severity": "High",
        "message": "Model predicts HIGH failure risk ({value:.0%})!",
    },
}

# ──────────────────────────────────────────────
# App UI settings
# ──────────────────────────────────────────────
APP_CONFIG = {
    "page_title": "Vehicle Health Monitor",
    "page_icon": "VH",
    "layout": "wide",
}

# Database path
DB_PATH = "sqlite:///vehicle_health.db"
