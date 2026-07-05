"""
Vehicle Health Monitor - main Streamlit application.
"""

import datetime

import streamlit as st

import run_git_task


import db as database
from ui import setup_app_page, render_sidebar, render_page_header, render_metric_cards


setup_app_page()


def show_auth_page() -> None:
    """Show login/register page."""
    st.markdown(
        """
    <div class="auth-hero">
        <div class="mark">VH</div>
        <h1>Vehicle Health Monitor</h1>
        <p>Predictive maintenance, sensor intelligence, model training, alerts, and reporting for connected vehicles.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="auth-container">', unsafe_allow_html=True)
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        with st.form("login_form"):
            st.markdown("#### Welcome back")
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login", use_container_width=True, type="primary")

            if submitted:
                if not username or not password:
                    st.error("Please fill in all fields.")
                else:
                    user = database.authenticate_user(username, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.user_id = user.id
                        st.session_state.username = user.username
                        st.success("Login successful.")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

    with tab_register:
        with st.form("register_form"):
            st.markdown("#### Create your account")
            col1, col2 = st.columns(2)
            with col1:
                reg_username = st.text_input("Username*", key="reg_username")
                reg_name = st.text_input("Full name", key="reg_name")
                reg_email = st.text_input("Email", key="reg_email")
            with col2:
                reg_password = st.text_input("Password*", type="password", key="reg_password")
                reg_password2 = st.text_input("Confirm password*", type="password", key="reg_password2")
                reg_phone = st.text_input("Phone", key="reg_phone")

            submitted = st.form_submit_button("Create account", use_container_width=True, type="primary")

            if submitted:
                if not reg_username or not reg_password:
                    st.error("Username and password are required.")
                elif reg_password != reg_password2:
                    st.error("Passwords do not match.")
                elif len(reg_password) < 6:
                    st.error("Password must be at least 6 characters.")
                else:
                    user = database.create_user(
                        username=reg_username,
                        password=reg_password,
                        name=reg_name,
                        email=reg_email,
                        phone=reg_phone,
                    )
                    if user:
                        st.success("Account created. You can log in now.")
                    else:
                        st.error("Username already exists. Please choose another.")

    st.markdown("</div>", unsafe_allow_html=True)


def _render_vehicle_list(vehicles) -> None:
    if not vehicles:
        st.info("No vehicles registered yet. Add your first vehicle to unlock dashboards and predictions.")
        return

    for vehicle in vehicles:
        title = f"{vehicle.vehicle_id_display} - {vehicle.model or 'Unknown model'}"
        with st.expander(title, expanded=False):
            uploads = database.get_uploads_for_vehicle(vehicle.id, st.session_state.user_id)
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Model", vehicle.model or "N/A")
            with col2:
                st.metric("Year", vehicle.manufacturing_year or "N/A")
            with col3:
                st.metric("Mileage", f"{vehicle.mileage:,.0f} km" if vehicle.mileage else "N/A")
            with col4:
                st.metric("Uploads", len(uploads))

            st.caption(
                f"Engine: {vehicle.engine_type or 'N/A'} | "
                f"Last service: {vehicle.last_service_date or 'N/A'}"
            )


def _render_workflow_links() -> None:
    st.markdown("### Workflow")
    items = [
        ("Dashboard", "Sensor trends, health score, data quality.", "pages/1_Dashboard.py"),
        ("Upload Data", "Validate CSVs and store cleaned readings.", "pages/2_Upload.py"),
        ("Train Models", "Compare classifiers and pick the best model.", "pages/3_ML_Training.py"),
        ("Predictions", "Run failure risk scoring with explanations.", "pages/4_Predictions.py"),
        ("Recommendations", "Review maintenance actions and alerts.", "pages/5_Recommendations.py"),
        ("Reports", "Generate a PDF summary for a selected vehicle.", "pages/8_Reports.py"),
    ]

    cols = st.columns(3)
    for index, (title, text, target) in enumerate(items):
        with cols[index % 3]:
            st.markdown(
                f"""
            <div class="section-card">
                <div class="status-pill status-info">{title}</div>
                <p style="margin:0.75rem 0 0;color:var(--ink-500);">{text}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )
            st.page_link(target, label=f"Open {title}")


def show_main_page() -> None:
    """Show the authenticated home page with vehicle management."""
    render_page_header(
        "Fleet Command Center",
        "Manage vehicles, inspect active risk, and move through the predictive maintenance workflow.",
        eyebrow="Operations",
    )

    vehicles = database.get_vehicles_for_user(st.session_state.user_id)
    total_alerts = len(database.get_active_alerts(st.session_state.user_id))
    models = database.get_all_trained_models(st.session_state.user_id)
    predictions = database.get_all_predictions_for_user(st.session_state.user_id)

    alert_color = "#dc2626" if total_alerts else "#16a34a"
    render_metric_cards(
        [
            (str(len(vehicles)), "Vehicles", None, "Registered assets"),
            (str(total_alerts), "Active Alerts", alert_color, "Needs attention"),
            (str(len(models)), "Models", None, "Trained classifiers"),
            (str(len(predictions)), "Predictions", None, "Risk checks run"),
        ]
    )

    st.markdown("---")
    tab_vehicles, tab_add = st.tabs(["My Vehicles", "Add Vehicle"])

    with tab_vehicles:
        _render_vehicle_list(vehicles)

    with tab_add:
        with st.form("add_vehicle_form"):
            st.markdown("#### Register a vehicle")
            col1, col2 = st.columns(2)
            with col1:
                v_id = st.text_input("Vehicle ID*", placeholder="e.g., VH-2026-001")
                v_model = st.text_input("Vehicle model", placeholder="e.g., Toyota Camry")
                v_year = st.number_input(
                    "Manufacturing year",
                    min_value=1990,
                    max_value=datetime.datetime.now().year,
                    value=min(2024, datetime.datetime.now().year),
                )
            with col2:
                v_engine = st.selectbox("Engine type", ["Gasoline", "Diesel", "Hybrid", "Electric", "Other"])
                v_mileage = st.number_input("Current mileage (km)", min_value=0, value=15000, step=1000)
                v_service = st.date_input(
                    "Last service date",
                    value=datetime.date.today() - datetime.timedelta(days=90),
                )

            submitted = st.form_submit_button("Register vehicle", use_container_width=True, type="primary")
            if submitted:
                if not v_id:
                    st.error("Vehicle ID is required.")
                else:
                    vehicle = database.create_vehicle(
                        user_id=st.session_state.user_id,
                        vehicle_id_display=v_id,
                        model=v_model,
                        manufacturing_year=v_year,
                        engine_type=v_engine,
                        mileage=v_mileage,
                        last_service_date=v_service,
                    )
                    if vehicle:
                        st.success(f"Vehicle {v_id} registered successfully.")
                        st.rerun()
                    else:
                        st.error(f"A vehicle with ID {v_id} already exists.")

    st.markdown("---")
    _render_workflow_links()


if st.session_state.authenticated:
    render_sidebar()
    show_main_page()
else:
    show_auth_page()
