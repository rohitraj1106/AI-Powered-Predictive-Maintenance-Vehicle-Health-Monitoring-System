"""
Maintenance History page - CRUD for service records and timeline view.
"""

import datetime

import pandas as pd
import streamlit as st

import db as database
from ui import setup_page, render_page_header, render_vehicle_banner, render_metric_cards


user_id, vehicle_id = setup_page("History | Vehicle Health", "VH", require_vehicle=True)

render_page_header(
    "Maintenance History",
    "Track completed services, parts replaced, cost, and notes for the selected vehicle.",
    eyebrow="Service Records",
)
render_vehicle_banner(vehicle_id, user_id)

tab_add, tab_history = st.tabs(["Add Record", "History"])

with tab_add:
    st.markdown("### Add Maintenance Record")
    with st.form("add_maintenance_form"):
        col1, col2 = st.columns(2)
        with col1:
            service_date = st.date_input("Service date*", value=datetime.date.today())
            service_type = st.selectbox(
                "Service type*",
                [
                    "Oil Change",
                    "Brake Inspection",
                    "Tire Replacement",
                    "Tire Rotation",
                    "Battery Replacement",
                    "Engine Service",
                    "Coolant Refill",
                    "Transmission Service",
                    "Air Filter Replacement",
                    "Spark Plug Replacement",
                    "Wheel Alignment",
                    "General Inspection",
                    "Other",
                ],
            )
        with col2:
            parts_replaced = st.text_input("Parts replaced", placeholder="e.g., Oil filter, brake pads")
            cost = st.number_input("Cost ($)", min_value=0.0, step=10.0, value=0.0)

        notes = st.text_area("Notes", placeholder="Additional service notes")

        submitted = st.form_submit_button("Save record", use_container_width=True, type="primary")
        if submitted:
            record = database.create_maintenance_record(
                vehicle_id=vehicle_id,
                user_id=user_id,
                service_date=service_date,
                service_type=service_type,
                parts_replaced=parts_replaced,
                cost=cost if cost > 0 else None,
                notes=notes,
            )
            if record:
                st.success("Maintenance record saved.")
                st.rerun()
            else:
                st.error("Failed to save record.")

with tab_history:
    records = database.get_maintenance_history(vehicle_id, user_id)

    if not records:
        st.info("No maintenance records yet.")
    else:
        total_cost = sum(record.cost for record in records if record.cost)
        last_date = records[0].service_date
        days_since = (datetime.date.today() - last_date).days if last_date else "N/A"

        render_metric_cards(
            [
                (f"${total_cost:,.2f}", "Total Cost", None, "Recorded spend"),
                (str(len(records)), "Services", None, "Records stored"),
                (str(days_since), "Days Since Service", "#d97706" if isinstance(days_since, int) and days_since > 180 else None, "Latest record"),
            ]
        )

        st.markdown("### Service Timeline")
        for i, record in enumerate(records):
            title = f"{record.service_type} - {record.service_date.strftime('%B %d, %Y') if record.service_date else 'N/A'}"
            with st.expander(title, expanded=(i == 0)):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**Service type:** {record.service_type}")
                    if record.parts_replaced:
                        st.markdown(f"**Parts replaced:** {record.parts_replaced}")
                    if record.cost:
                        st.markdown(f"**Cost:** ${record.cost:,.2f}")
                    if record.notes:
                        st.markdown(f"**Notes:** {record.notes}")
                    st.caption(f"Created: {record.created_at.strftime('%Y-%m-%d %H:%M') if record.created_at else 'N/A'}")
                with col2:
                    if st.button("Delete", key=f"del_{record.id}"):
                        if database.delete_maintenance_record(record.id, user_id):
                            st.success("Record deleted.")
                            st.rerun()

        st.markdown("---")
        st.markdown("### Table View")
        table_data = [
            {
                "Date": record.service_date.strftime("%Y-%m-%d") if record.service_date else "N/A",
                "Service": record.service_type,
                "Parts": record.parts_replaced or "-",
                "Cost": f"${record.cost:,.2f}" if record.cost else "-",
                "Notes": (record.notes[:50] + "...") if record.notes and len(record.notes) > 50 else (record.notes or "-"),
            }
            for record in records
        ]
        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
