"""
Recommendations page - maintenance recommendations and alert management.
"""

import pandas as pd
import streamlit as st

import db as database
from alerts import check_and_generate_alerts, get_severity_color, get_severity_icon
from recommendations import get_recommendations
from ui import setup_page, render_page_header, render_vehicle_banner


user_id, vehicle_id = setup_page("Recommendations | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Maintenance Actions",
    "Turn prediction results and sensor anomalies into prioritized service work.",
    eyebrow="Recommendations",
)
render_vehicle_banner(vehicle_id, user_id)

latest_pred = database.get_latest_prediction(vehicle_id, user_id)
vehicle = database.get_vehicle_by_id(vehicle_id, user_id)

tab_recs, tab_alerts = st.tabs(["Recommendations", "Alerts"])

with tab_recs:
    if not latest_pred:
        st.info("No predictions available. Run a prediction first to generate maintenance recommendations.")
        st.page_link("pages/4_Predictions.py", label="Go to Predictions")
    else:
        st.markdown(
            f"""
        <div class="section-card">
            <span class="status-pill status-info">Latest prediction</span>
            <p style="margin:0.75rem 0 0;color:var(--ink-700);">
                {latest_pred.prediction} with {latest_pred.failure_prob:.1%} failure probability.
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )

        df = database.get_sensor_readings(vehicle_id, user_id)
        sensor_data = df.iloc[-1].to_dict() if not df.empty else {}

        vehicle_info = {
            "last_service_date": str(vehicle.last_service_date) if vehicle and vehicle.last_service_date else None,
            "mileage": vehicle.mileage if vehicle else None,
        }

        recs = get_recommendations(
            failure_prob=latest_pred.failure_prob,
            sensor_data=sensor_data,
            vehicle_info=vehicle_info,
        )

        if recs:
            for rec in recs:
                priority_color = rec["priority_color"]
                st.markdown(
                    f"""
                <div class="rec-card" style="border-left:5px solid {priority_color};">
                    <div style="display:flex;justify-content:space-between;gap:1rem;align-items:flex-start;flex-wrap:wrap;">
                        <div>
                            <span class="priority-badge" style="background:{priority_color};color:white;">{rec['priority']}</span>
                            <span class="sensor-name">{rec['sensor_label']}</span>
                        </div>
                        <div style="font-size:0.85rem;color:var(--ink-500);font-weight:700;">Due: {rec['recommended_date']}</div>
                    </div>
                    <p class="action">{rec['action']}</p>
                    <p class="description">{rec['description']}</p>
                    <p class="meta">Current: {rec['current_value']} | Normal: {rec['normal_range']}</p>
                </div>
                """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No immediate maintenance actions are required.")

with tab_alerts:
    st.markdown("### Alert Management")

    if st.button("Check for new alerts", use_container_width=True):
        df = database.get_sensor_readings(vehicle_id, user_id)
        if df.empty:
            st.info("No sensor data is available for alert checks.")
        else:
            latest_row = df.iloc[-1].to_dict()
            failure_prob = latest_pred.failure_prob if latest_pred else None
            vehicle_info = {
                "last_service_date": str(vehicle.last_service_date) if vehicle and vehicle.last_service_date else None,
                "mileage": vehicle.mileage if vehicle else None,
            }

            new_alerts = check_and_generate_alerts(
                sensor_data=latest_row,
                vehicle_id=vehicle_id,
                user_id=user_id,
                failure_prob=failure_prob,
                vehicle_info=vehicle_info,
            )

            if new_alerts:
                st.warning(f"{len(new_alerts)} new alert(s) generated.")
            else:
                st.success("No new alerts.")

    st.markdown("---")

    active_alerts = database.get_active_alerts(user_id, vehicle_id)
    if active_alerts:
        st.markdown(f"### Active Alerts ({len(active_alerts)})")
        for alert in active_alerts:
            severity_color = get_severity_color(alert.severity)
            severity_label = get_severity_icon(alert.severity)

            col_alert, col_dismiss = st.columns([5, 1])
            with col_alert:
                st.markdown(
                    f"""
                <div class="deviation-card" style="background:{severity_color}10;border-left:4px solid {severity_color};">
                    <b>{severity_label} [{alert.severity}]</b> {alert.message}
                    <br><span style="font-size:0.75rem;color:var(--ink-500);">
                        {alert.created_at.strftime('%Y-%m-%d %H:%M') if alert.created_at else 'N/A'}</span>
                </div>
                """,
                    unsafe_allow_html=True,
                )
            with col_dismiss:
                if st.button("Dismiss", key=f"dismiss_{alert.id}"):
                    database.dismiss_alert(alert.id, user_id)
                    st.rerun()
    else:
        st.success("No active alerts.")

    st.markdown("---")
    st.markdown("### Alert History")
    all_alerts = database.get_all_alerts(user_id, vehicle_id)
    if all_alerts:
        alert_data = [
            {
                "Date": alert.created_at.strftime("%Y-%m-%d %H:%M") if alert.created_at else "N/A",
                "Severity": alert.severity,
                "Type": alert.alert_type,
                "Message": alert.message,
                "Status": "Dismissed" if alert.is_dismissed else "Active",
            }
            for alert in all_alerts[:20]
        ]
        st.dataframe(pd.DataFrame(alert_data), use_container_width=True, hide_index=True)
    else:
        st.info("No alert history yet.")
