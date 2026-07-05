"""
Shared Streamlit UI helpers for page setup, navigation, and reusable display blocks.
"""

from html import escape
from pathlib import Path

import streamlit as st

import db as database
from config import APP_CONFIG

_STYLES_PATH = Path(__file__).with_name("ui_styles.css")


def _load_css() -> str:
    return _STYLES_PATH.read_text(encoding="utf-8")


def init_session_state() -> None:
    """Ensure core session keys exist on every page load."""
    defaults = {
        "authenticated": False,
        "user_id": None,
        "username": None,
        "selected_vehicle_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def inject_styles() -> None:
    st.markdown(f"<style>{_load_css()}</style>", unsafe_allow_html=True)


def inject_theme_toggle() -> None:
    """Floating dark/light mode toggle persisted in localStorage."""
    st.markdown(
        """
<button class="floating-theme-toggle" onclick="toggleTheme()" title="Toggle theme">MODE</button>
<script>
(function() {
    const key = 'vhm_dark_mode';
    let stored = localStorage.getItem(key);
    if (stored === null) {
        stored = window.matchMedia('(prefers-color-scheme: dark)').matches ? '1' : '0';
        localStorage.setItem(key, stored);
    }
    const body = window.parent.document.body;
    if (!body) return;
    body.classList.toggle('dark-mode', stored === '1');
})();
function toggleTheme() {
    const key = 'vhm_dark_mode';
    const body = window.parent.document.body;
    if (!body) return;
    const nextDark = !body.classList.contains('dark-mode');
    body.classList.toggle('dark-mode', nextDark);
    localStorage.setItem(key, nextDark ? '1' : '0');
}
</script>
""",
        unsafe_allow_html=True,
    )


def logout() -> None:
    st.session_state.authenticated = False
    st.session_state.user_id = None
    st.session_state.username = None
    st.session_state.selected_vehicle_id = None


def render_sidebar() -> None:
    """Sidebar with user context, vehicle selector, and active alerts."""
    with st.sidebar:
        username = escape(str(st.session_state.get("username") or "Operator"))
        st.markdown(
            f"""
        <div class="sidebar-user-card">
            <div class="nav-section-label">Signed in</div>
            <div class="username">{username}</div>
            <div class="role">Fleet Manager</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="nav-section-label">Vehicle Selection</div>', unsafe_allow_html=True)

        vehicles = database.get_vehicles_for_user(st.session_state.user_id)
        if vehicles:
            vehicle_options = {v.id: f"{v.vehicle_id_display} - {v.model or 'Unknown'}" for v in vehicles}
            selected = st.selectbox(
                "Select vehicle",
                options=list(vehicle_options.keys()),
                format_func=lambda x: vehicle_options[x],
                key="vehicle_selector",
            )
            st.session_state.selected_vehicle_id = selected
        else:
            st.info("No vehicles registered. Add one on the Home page.")
            st.session_state.selected_vehicle_id = None

        st.divider()

        if st.session_state.selected_vehicle_id:
            active_alerts = database.get_active_alerts(
                st.session_state.user_id, st.session_state.selected_vehicle_id
            )
            if active_alerts:
                st.markdown('<div class="nav-section-label">Active Alerts</div>', unsafe_allow_html=True)
                st.markdown(f"**{len(active_alerts)} active**")
                for alert in active_alerts[:3]:
                    severity_class = escape(str(alert.severity).lower())
                    message = escape(str(alert.message))
                    st.markdown(
                        f'<div class="alert-banner alert-{severity_class}">{message}</div>',
                        unsafe_allow_html=True,
                    )
                if len(active_alerts) > 3:
                    st.caption(f"+{len(active_alerts) - 3} more alerts")
                st.divider()

        if st.button("Log out", use_container_width=True):
            logout()
            st.rerun()


def setup_app_page() -> None:
    """Initialize the home page. Call before any other Streamlit output."""
    st.set_page_config(
        page_title=APP_CONFIG["page_title"],
        page_icon=APP_CONFIG["page_icon"],
        layout=APP_CONFIG["layout"],
        initial_sidebar_state="expanded",
    )
    database.init_db()
    init_session_state()
    inject_styles()
    inject_theme_toggle()


def setup_page(page_title: str, page_icon: str = "VH", *, require_vehicle: bool = False) -> tuple[int, int | None]:
    """
    Standard setup for authenticated sub-pages.

    Returns (user_id, vehicle_id). Stops execution if authentication or vehicle selection is missing.
    """
    st.set_page_config(
        page_title=page_title,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    database.init_db()
    init_session_state()
    inject_styles()
    inject_theme_toggle()

    if not st.session_state.get("authenticated"):
        st.warning("Please log in from the Home page to access this feature.")
        st.page_link("app.py", label="Go to login")
        st.stop()

    render_sidebar()
    user_id = st.session_state.user_id
    vehicle_id = st.session_state.get("selected_vehicle_id")

    if require_vehicle and not vehicle_id:
        st.info("Select a vehicle from the sidebar or register one on the Home page.")
        st.page_link("app.py", label="Manage vehicles")
        st.stop()

    return user_id, vehicle_id


def render_page_header(title: str, subtitle: str, eyebrow: str = "Vehicle Health Monitor") -> None:
    st.markdown(
        f"""
    <div class="main-header">
        <div class="eyebrow">{escape(eyebrow)}</div>
        <h1>{escape(title)}</h1>
        <p>{escape(subtitle)}</p>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_vehicle_banner(vehicle_id: int, user_id: int) -> None:
    vehicle = database.get_vehicle_by_id(vehicle_id, user_id)
    if vehicle:
        mileage = f"{vehicle.mileage:,.0f} km" if vehicle.mileage is not None else "No mileage"
        st.markdown(
            f"""
        <div class="vehicle-card">
            <strong>{escape(vehicle.vehicle_id_display)}</strong>
            <span>{escape(vehicle.model or 'Unknown model')}</span>
            <span>{escape(vehicle.engine_type or 'N/A')} engine</span>
            <span>{escape(mileage)}</span>
        </div>
        """,
            unsafe_allow_html=True,
        )


def render_metric_cards(items: list[tuple]) -> None:
    """Render responsive metric cards. Tuple: value, label, optional color, optional caption."""
    if not items:
        return

    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        value = str(item[0])
        label = str(item[1])
        color = item[2] if len(item) > 2 else None
        caption = str(item[3]) if len(item) > 3 and item[3] is not None else ""
        style = f' style="color:{escape(str(color))};"' if color else ""
        caption_html = f'<div class="caption">{escape(caption)}</div>' if caption else ""
        with col:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="label">{escape(label)}</div>
                <div class="value"{style}>{escape(value)}</div>
                {caption_html}
            </div>
            """,
                unsafe_allow_html=True,
            )


def clear_vehicle_session_cache(session_prefix: str, vehicle_id: int | None) -> None:
    """Clear cached page results when the selected vehicle changes."""
    cache_key = f"_{session_prefix}_vehicle"
    if st.session_state.get(cache_key) != vehicle_id:
        for key in list(st.session_state.keys()):
            if key.startswith(session_prefix):
                del st.session_state[key]
        st.session_state[cache_key] = vehicle_id
