"""
Upload page - CSV sensor data upload, validation, and preprocessing.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import db as database
from config import SENSOR_COLUMNS, SENSOR_THRESHOLDS
from preprocessing import preprocess
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards
from utils import validate_and_normalize_csv


user_id, vehicle_id = setup_page("Upload Data | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Data Intake",
    "Upload sensor CSV files, validate the schema, clean the readings, and save them for analysis.",
    eyebrow="Upload",
)
render_vehicle_banner(vehicle_id, user_id)

sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_sensor_data.csv"
if sample_path.exists():
    st.download_button(
        label="Download sample CSV",
        data=sample_path.read_bytes(),
        file_name="sample_sensor_data.csv",
        mime="text/csv",
        help="Use this sample file to explore the upload and ML workflow.",
    )

with st.expander("Expected CSV format", expanded=False):
    schema_data = [{"Column": "timestamp", "Description": "Date/time of reading", "Unit": "datetime"}]
    schema_data.extend(
        {
            "Column": col,
            "Description": SENSOR_THRESHOLDS[col]["label"],
            "Unit": SENSOR_THRESHOLDS[col]["unit"],
        }
        for col in SENSOR_COLUMNS
    )
    st.dataframe(pd.DataFrame(schema_data), use_container_width=True, hide_index=True)
    st.info(
        "Column aliases are supported, for example engine_temperature maps to engine_temp. "
        "Include an optional failure_label column with 0/1 values for supervised training."
    )

uploaded_file = st.file_uploader(
    "Upload CSV file",
    type=["csv"],
    help="Upload a CSV with vehicle sensor readings.",
)

if uploaded_file:
    st.markdown("---")

    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.stop()

    render_metric_cards(
        [
            (uploaded_file.name, "File", None, "Uploaded source"),
            (f"{len(raw_df):,}", "Raw Rows", None, "Before validation"),
            (str(len(raw_df.columns)), "Columns", None, "Detected fields"),
        ]
    )

    st.markdown("### 1. Schema Validation")
    validated_df, errors = validate_and_normalize_csv(raw_df)

    if errors:
        st.error("Validation failed.")
        for err in errors:
            st.markdown(f"- {err}")
        st.stop()

    st.success("Schema validation passed.")
    st.caption(f"Columns matched: {', '.join(validated_df.columns.tolist())}")

    st.markdown("### 2. Data Preview")
    st.dataframe(validated_df.head(10), use_container_width=True)

    st.markdown("### 3. Preprocessing")
    with st.spinner("Running preprocessing pipeline..."):
        cleaned_df, log_entries = preprocess(validated_df.copy())

    st.markdown("#### Preprocessing Log")
    for entry in log_entries:
        st.markdown(f"- {entry}")

    has_user_label = "failure_label" in raw_df.columns
    if has_user_label:
        st.info("Labeling mode: using the failure_label column from your CSV.")
    else:
        st.warning(
            "Labeling mode: synthetic labels generated from threshold rules. "
            "For production training, include historical failure_label data."
        )

    st.markdown("#### Cleaned Data Preview")
    st.dataframe(cleaned_df.head(10), use_container_width=True)

    st.markdown("### 4. Save to Database")
    removed = len(validated_df) - len(cleaned_df)
    render_metric_cards(
        [
            (f"{len(validated_df):,}", "Validated Rows", None, "Ready for cleaning"),
            (f"{len(cleaned_df):,}", "Cleaned Rows", None, "Ready to save"),
            (f"{removed:,}", "Rows Removed", "#d97706" if removed else "#16a34a", "During preprocessing"),
        ]
    )

    if st.button("Save cleaned data", type="primary", use_container_width=True):
        with st.spinner("Saving to database..."):
            try:
                upload = database.create_sensor_upload(
                    vehicle_id=vehicle_id,
                    user_id=user_id,
                    filename=uploaded_file.name,
                    row_count_raw=len(validated_df),
                    row_count_clean=len(cleaned_df),
                    preprocessing_log=json.dumps(log_entries),
                )

                n_saved = database.save_sensor_readings(
                    upload_id=upload.id,
                    vehicle_id=vehicle_id,
                    user_id=user_id,
                    df=cleaned_df,
                )

                st.success(f"Saved {n_saved} sensor readings.")
                st.page_link("pages/1_Dashboard.py", label="View Dashboard")
            except Exception as e:
                st.error(f"Error saving data: {e}")

st.markdown("---")
st.markdown("### Upload History")

uploads = database.get_uploads_for_vehicle(vehicle_id, user_id)

if not uploads:
    st.info("No uploads yet for this vehicle.")
else:
    for upload in uploads:
        title = f"{upload.filename} - {upload.upload_time.strftime('%Y-%m-%d %H:%M') if upload.upload_time else 'N/A'}"
        with st.expander(title, expanded=False):
            removed = (upload.row_count_raw or 0) - (upload.row_count_clean or 0)
            render_metric_cards(
                [
                    (str(upload.row_count_raw), "Raw Rows", None, None),
                    (str(upload.row_count_clean), "Cleaned Rows", None, None),
                    (str(removed), "Rows Removed", "#d97706" if removed else "#16a34a", None),
                ]
            )

            if upload.preprocessing_log:
                try:
                    log = json.loads(upload.preprocessing_log)
                    st.markdown("**Preprocessing steps:**")
                    for entry in log:
                        st.markdown(f"- {entry}")
                except json.JSONDecodeError:
                    st.text(upload.preprocessing_log)
