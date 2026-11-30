"""NusaInsight Home dashboard.

Combines:
1. Full-visibility Platform KPI cards (zero text truncation, consistent dimensions).
2. Location-based real-time weather and air-quality monitoring using Open-Meteo
   Public APIs with a single primary location reference (City / Regency).
3. Dedicated 4-card automatic System Status row (MongoDB Atlas, Open-Meteo Public API,
   Groq AI via cached models.list, and Streamlit Runtime) with no manual test button.
4. Balanced Quick ML Catalog Explorer and Recent Activity panels.
"""
from __future__ import annotations

import hashlib
import html
from datetime import datetime, timedelta, timezone
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from custom_dataset_manager import get_custom_dataset_catalog
from data_utils import (
    WIB_TZ,
    format_timestamp_wib,
    get_algorithm_counts,
    get_database_status,
    parse_timestamp_utc,
    read_secret,
)
from realtime_data import (
    INDONESIAN_LOCATIONS,
    compute_timeseries_summary,
    describe_weather_code,
    fetch_realtime_location_dataset,
    fetch_regional_comparison,
    interpret_us_aqi,
    render_browser_geolocation_button,
    reverse_geocode_coordinates,
    search_locations_open_meteo,
)


NAVY = "#102632"
TEAL = "#0F766E"
AMBER = "#D97706"


# ---------------------------------------------------------------------------
# Reusable Centered KPI & Aligned Equal-Height System Status Grids
# ---------------------------------------------------------------------------
def _kpi_card_html(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = TEAL,
    compact: bool = False,
) -> str:
    """Build HTML for one equal-height KPI card with a centered value."""
    classes = ["ni-kpi-card"]
    if compact:
        classes.append("ni-kpi-compact")
    if not subtitle:
        classes.append("ni-kpi-no-sub")
    sub_html = (
        f'<div class="ni-kpi-sub">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    return (
        f'<div class="{" ".join(classes)}">'
        f'  <div class="ni-kpi-label">'
        f'    <span class="ni-kpi-dot" style="background:{accent};"></span>'
        f'    <span>{html.escape(label)}</span>'
        f'  </div>'
        f'  <div class="ni-kpi-value">{html.escape(value)}</div>'
        f'  {sub_html}'
        f'</div>'
    )


def _render_kpi_grid(
    cards: list[tuple[str, str, str, str]],
    cols: int = 4,
    compact: bool = False,
):
    """Render a responsive CSS grid of equal-height KPI cards with centered values."""
    grid_cls = f"ni-kpi-grid ni-kpi-grid-{cols}"
    cards_html = "".join(
        _kpi_card_html(label, value, subtitle, accent, compact=compact)
        for label, value, subtitle, accent in cards
    )
    st.html(f'<div class="ni-grid-wrap"><div class="{grid_cls}">{cards_html}</div></div>')


def _kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = TEAL,
    compact: bool = False,
):
    """Render a single centered, non-truncating KPI card."""
    st.html(_kpi_card_html(label, value, subtitle, accent, compact=compact))


def _system_status_card_html(name: str, status_label: str, ok: bool, detail: str) -> str:
    """Build HTML for one aligned, equal-height System Status card."""
    dot_color = "#16A34A" if ok else "#D97706"
    pill_bg = "#DCFCE7" if ok else "#FEF3C7"
    pill_fg = "#166534" if ok else "#92400E"
    border_col = "#BBF7D0" if ok else "#FDE68A"
    return (
        f'<div class="ni-sys-card" style="border-color:{border_col};">'
        f'  <div class="ni-sys-top">'
        f'    <div class="ni-sys-name">{html.escape(name)}</div>'
        f'    <div class="ni-sys-badge-row">'
        f'      <span class="ni-sys-badge" style="background:{pill_bg};color:{pill_fg};">'
        f'        <span class="ni-sys-dot" style="background:{dot_color};"></span>'
        f'        <span>{html.escape(status_label)}</span>'
        f'      </span>'
        f'    </div>'
        f'  </div>'
        f'  <div class="ni-sys-detail">{html.escape(detail)}</div>'
        f'</div>'
    )


def _render_system_status_grid(services: list[tuple[str, str, bool, str]]):
    """Render all System Status cards inside a responsive equal-height grid."""
    cards_html = "".join(
        _system_status_card_html(name, status_label, ok, detail)
        for name, status_label, ok, detail in services
    )
    st.html(f'<div class="ni-grid-wrap"><div class="ni-sys-grid">{cards_html}</div></div>')


def _system_status_card(name: str, status_label: str, ok: bool, detail: str):
    """Render one dedicated System Status card."""
    st.html(_system_status_card_html(name, status_label, ok, detail))


# ---------------------------------------------------------------------------
# Automatic, Cached Groq API Connectivity Check (Zero Completion Tokens)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, max_entries=4, show_spinner=False)
def _check_groq_status_cached(
    _api_key: str,
    key_fingerprint: str,
    model_name: str,
) -> tuple[str, bool, str]:
    """Automatically verify Groq API connectivity using client.models.list().

    Cached for 5 minutes to prevent excessive API calls across reruns.
    Never exposes API keys or fabricates status values.
    """
    _ = key_fingerprint
    if not _api_key:
        return "Unavailable", False, "GROQ_API_KEY is not configured in Secrets."

    try:
        from groq import Groq

        client = Groq(api_key=_api_key, timeout=8.0, max_retries=0)
        models_page = client.models.list()
        available_ids = {
            getattr(m, "id", "") for m in (getattr(models_page, "data", None) or [])
        }
        if available_ids and model_name not in available_ids:
            return (
                "Active",
                True,
                f"API reachable ({len(available_ids)} models available; verify model '{model_name}').",
            )
        return "Active", True, f"Verified live · Model: {model_name}"
    except ImportError:
        return "Unavailable", False, "The groq package is not installed."
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        if status_code == 401:
            return "Disconnected", False, "Authentication failed (401). Check GROQ_API_KEY."
        if status_code == 403:
            return "Disconnected", False, "Access denied (403). Check Groq project permissions."
        if status_code == 429:
            return "Unavailable", False, "Rate limit reached (429). Retries after cache expiry."
        return "Disconnected", False, f"Unable to reach Groq API ({type(exc).__name__})."


# ---------------------------------------------------------------------------
# MongoDB Actual Platform Summary (Periodically Updated Operational Data)
# ---------------------------------------------------------------------------
def _read_database_summary() -> dict[str, Any]:
    """Read verified counts, 7-day activity, and recent events from MongoDB Atlas."""
    db, mongo_status, database_name, safe_hint = get_database_status()
    summary: dict[str, Any] = {
        "connected": db is not None,
        "mongo_status": mongo_status,
        "database_name": database_name,
        "hint": safe_hint,
        "document_count": None,
        "collection_count": 0,
        "comment_count": None,
        "training_count": None,
        "custom_dataset_count": 0,
        "activity_7d": pd.DataFrame(),
        "recent": [],
    }
    if db is None:
        return summary

    try:
        collections = [
            name for name in db.list_collection_names() if not name.startswith("system.")
        ]
        summary["collection_count"] = len(collections)
        logical_collections = [
            name
            for name in collections
            if name not in {"model_artifacts.chunks", "connection_checks"}
        ]
        summary["document_count"] = sum(
            db[name].count_documents({}) for name in logical_collections
        )
        summary["comment_count"] = (
            db["community_posts"].count_documents({})
            if "community_posts" in collections
            else 0
        )
        summary["training_count"] = (
            db["training_logs"].count_documents({})
            if "training_logs" in collections
            else 0
        )
        summary["custom_dataset_count"] = (
            db["custom_datasets"].count_documents({})
            if "custom_datasets" in collections
            else 0
        )

        today_wib = datetime.now(WIB_TZ).date()
        days = [today_wib - timedelta(days=offset) for offset in range(6, -1, -1)]
        day_counts = {d: {"Comments": 0, "Model Training": 0} for d in days}

        events: list[dict[str, Any]] = []
        if "community_posts" in collections:
            posts = list(
                db["community_posts"]
                .find({}, {"author": 1, "text": 1, "created_at": 1})
                .sort("_id", -1)
                .limit(100)
            )
            for idx, post in enumerate(posts):
                dt_utc = parse_timestamp_utc(post.get("created_at"))
                if dt_utc:
                    wib_day = dt_utc.astimezone(WIB_TZ).date()
                    if wib_day in day_counts:
                        day_counts[wib_day]["Comments"] += 1
                if idx < 8:
                    events.append(
                        {
                            "date": dt_utc,
                            "type": "Comment",
                            "title": str(post.get("author") or "Community comment"),
                            "detail": str(post.get("text") or "Saved comment"),
                        }
                    )

        if "training_logs" in collections:
            logs = list(
                db["training_logs"]
                .find({}, {"created_at": 1, "model_name": 1, "dataset": 1, "task": 1})
                .sort("created_at", -1)
                .limit(100)
            )
            for idx, rec in enumerate(logs):
                dt_utc = parse_timestamp_utc(rec.get("created_at"))
                if dt_utc:
                    wib_day = dt_utc.astimezone(WIB_TZ).date()
                    if wib_day in day_counts:
                        day_counts[wib_day]["Model Training"] += 1
                if idx < 6:
                    model = rec.get("model_name") or "ML Model"
                    ds_name = rec.get("dataset") or ""
                    events.append(
                        {
                            "date": dt_utc,
                            "type": "Training",
                            "title": f"Retraining · {model}",
                            "detail": f"{rec.get('task', 'ML')} — {ds_name}" if ds_name else str(model),
                        }
                    )

        if "dataset_uploads" in collections:
            for rec in db["dataset_uploads"].find({}).sort("created_at", -1).limit(5):
                events.append(
                    {
                        "date": parse_timestamp_utc(rec.get("created_at")),
                        "type": "Upload",
                        "title": "Dataset uploaded",
                        "detail": str(rec.get("dataset_name") or rec.get("filename") or "CSV"),
                    }
                )

        events.sort(
            key=lambda item: item["date"] or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        summary["recent"] = events[:5]

        rows_7d = []
        for d in days:
            label = d.strftime("%a %d/%m")
            rows_7d.append(
                {
                    "Day": label,
                    "Comments": day_counts[d]["Comments"],
                    "Model Training": day_counts[d]["Model Training"],
                }
            )
        summary["activity_7d"] = pd.DataFrame(rows_7d)

    except Exception:
        summary["mongo_status"] = "Disconnected"
        summary["connected"] = False

    return summary


# ---------------------------------------------------------------------------
# Location State Manager for Home Real-Time Dashboard
# ---------------------------------------------------------------------------
def _get_default_location() -> dict[str, Any]:
    default_loc = dict(INDONESIAN_LOCATIONS[0])
    default_loc["source"] = "Manual Selection (Indonesia Directory)"
    return default_loc


def _ensure_active_location() -> dict[str, Any]:
    loc = st.session_state.get("ni_active_location")
    if not loc or "city_regency" not in loc:
        st.session_state["ni_active_location"] = _get_default_location()
    if "ni_realtime_nonce" not in st.session_state:
        st.session_state["ni_realtime_nonce"] = 0
    return st.session_state["ni_active_location"]


def _render_realtime_location_section() -> dict[str, Any]:
    """Render location-based real-time weather and air quality dashboard on Home."""
    active_loc = _ensure_active_location()

    with st.container(border=True):
        title_col, badge_col = st.columns([2.2, 1.4], vertical_alignment="center")
        with title_col:
            st.subheader(
                "Location-Based Real-Time Dataset",
                anchor=False,
                icon=":material/public:",
            )
            st.caption(
                "Live weather and air-quality observations retrieved from Open-Meteo Public API "
                "using your authorized browser GPS location or manual selection."
            )
        with badge_col:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge("Real-Time API", icon=":material/sensors:", color="green")
                st.badge("Open-Meteo", icon=":material/verified:", color="blue")

        ctrl1, ctrl2, ctrl3 = st.columns([1.25, 1.65, 0.7], vertical_alignment="bottom")

        with ctrl1:
            st.caption("Automatic detection (requires browser permission)")
            geo_event = render_browser_geolocation_button(key="ni_home_geo_btn")
            if geo_event and isinstance(geo_event, dict):
                ev_ts = geo_event.get("ts")
                if ev_ts != st.session_state.get("ni_last_geo_ts"):
                    st.session_state["ni_last_geo_ts"] = ev_ts
                    if geo_event.get("status") == "ok":
                        with st.spinner("Resolving City / Regency, Province, and Country..."):
                            resolved = reverse_geocode_coordinates(
                                geo_event["lat"], geo_event["lon"]
                            )
                        st.session_state["ni_active_location"] = resolved
                        st.session_state["ni_geo_feedback"] = (
                            "success",
                            f"Browser GPS detected: {resolved['label']} "
                            f"(±{int(geo_event.get('accuracy', 0))} m).",
                        )
                        st.rerun()
                    else:
                        st.session_state["ni_geo_feedback"] = (
                            "warning",
                            str(
                                geo_event.get("message")
                                or "Geolocation unavailable. Please select a location manually."
                            ),
                        )

        with ctrl2:
            provinces = sorted({item["province"] for item in INDONESIAN_LOCATIONS})
            loc_labels = [item["label"] for item in INDONESIAN_LOCATIONS]
            current_idx = (
                loc_labels.index(active_loc["label"])
                if active_loc.get("label") in loc_labels
                else 0
            )
            manual_choice = st.selectbox(
                "Manual location (City / Regency, Province — Indonesia)",
                options=loc_labels,
                index=current_idx,
                key="ni_manual_id_location",
            )
            if st.session_state.get("ni_prev_manual_choice") != manual_choice:
                st.session_state["ni_prev_manual_choice"] = manual_choice
                chosen_item = next(
                    (x for x in INDONESIAN_LOCATIONS if x["label"] == manual_choice),
                    None,
                )
                if chosen_item and (
                    active_loc.get("label") != chosen_item["label"]
                    and not active_loc.get("source", "").startswith("Browser GPS")
                    and not active_loc.get("source", "").startswith("Manual Search")
                ):
                    updated = dict(chosen_item)
                    updated["source"] = "Manual Selection (Indonesia Directory)"
                    st.session_state["ni_active_location"] = updated
                    active_loc = updated

        with ctrl3:
            if st.button(
                "Refresh Data",
                key="ni_refresh_realtime",
                width="stretch",
                type="primary",
                icon=":material/refresh:",
            ):
                st.session_state["ni_realtime_nonce"] += 1
                st.rerun()

        if active_loc.get("label") != manual_choice:
            if st.button(
                f"Switch back to {manual_choice}",
                key="ni_apply_manual_location",
                icon=":material/location_on:",
            ):
                chosen_item = next(
                    x for x in INDONESIAN_LOCATIONS if x["label"] == manual_choice
                )
                updated = dict(chosen_item)
                updated["source"] = "Manual Selection (Indonesia Directory)"
                st.session_state["ni_active_location"] = updated
                st.rerun()

        geo_feedback = st.session_state.pop("ni_geo_feedback", None)
        if geo_feedback:
            level, msg = geo_feedback
            if level == "success":
                st.success(msg, icon=":material/my_location:")
            else:
                st.warning(msg, icon=":material/location_off:")

        with st.expander(
            "Search another City / Regency (Indonesia & Global)",
            icon=":material/search:",
        ):
            search_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
            with search_col:
                city_query = st.text_input(
                    "Enter city or regency name",
                    placeholder="e.g., Purwokerto, Bukittinggi, Singapore, Tokyo...",
                    key="ni_city_search_query",
                )
            with btn_col:
                search_clicked = st.button(
                    "Search",
                    key="ni_city_search_btn",
                    width="stretch",
                    icon=":material/travel_explore:",
                )

            if search_clicked and city_query.strip():
                found, search_err = search_locations_open_meteo(city_query)
                st.session_state["ni_city_search_results"] = found
                st.session_state["ni_city_search_error"] = search_err

            if st.session_state.get("ni_city_search_error"):
                st.warning(st.session_state["ni_city_search_error"])

            search_results = st.session_state.get("ni_city_search_results") or []
            if search_results:
                pick_col, apply_col = st.columns([3, 1], vertical_alignment="bottom")
                with pick_col:
                    selected_search_label = st.selectbox(
                        "Matching locations",
                        options=[item["label"] for item in search_results],
                        key="ni_city_search_pick",
                    )
                with apply_col:
                    if st.button(
                        "Apply location",
                        key="ni_city_search_apply",
                        type="primary",
                        width="stretch",
                    ):
                        picked = next(
                            item
                            for item in search_results
                            if item["label"] == selected_search_label
                        )
                        st.session_state["ni_active_location"] = picked
                        st.rerun()

        # --- Single Primary Location Reference (3 full-visibility equal-height cards) ---
        active_loc = st.session_state["ni_active_location"]
        primary_loc_name = active_loc.get("city_regency", "Unavailable")
        _render_kpi_grid(
            [
                ("City / Regency", primary_loc_name, "Primary location reference", TEAL),
                (
                    "Province / Region",
                    active_loc.get("province", "Unavailable"),
                    "Administrative province",
                    "#3B82F6",
                ),
                (
                    "Country",
                    active_loc.get("country", "Unavailable"),
                    f"Coords: {active_loc['lat']:.4f}, {active_loc['lon']:.4f}",
                    NAVY,
                ),
            ],
            cols=3,
            compact=True,
        )

        st.caption(
            f"Location source: **{active_loc.get('source', 'Manual Selection')}** · "
            f"Quick directory covers {len(INDONESIAN_LOCATIONS)} cities/regencies across {len(provinces)} Indonesian provinces."
        )

        # --- Fetch Real-Time Data ---
        rt = fetch_realtime_location_dataset(
            active_loc["lat"],
            active_loc["lon"],
            refresh_nonce=st.session_state["ni_realtime_nonce"],
        )

        if not rt["ok"]:
            st.error(
                f"Real-time dataset could not be retrieved. {rt.get('error') or ''} "
                "NusaInsight never displays fabricated numbers when live APIs are unreachable.",
                icon=":material/cloud_off:",
            )
            st.caption(
                f"Target provider: {rt['source_name']} · "
                f"Last attempt: {rt['fetched_at_display']}"
            )
            return rt

        # --- Real-Time KPI Row (5 non-truncating cards) ---
        cw = rt.get("current_weather") or {}
        caq = rt.get("current_aq") or {}

        temp_val = cw.get("temperature_2m")
        feels_val = cw.get("apparent_temperature")
        hum_val = cw.get("relative_humidity_2m")
        wind_val = cw.get("wind_speed_10m")
        pressure_val = cw.get("pressure_msl")
        rain_val = cw.get("precipitation")
        weather_desc = describe_weather_code(cw.get("weather_code"))

        pm25_val = caq.get("pm2_5")
        aqi_val = caq.get("us_aqi")
        aqi_label, aqi_color = interpret_us_aqi(aqi_val)

        _render_kpi_grid(
            [
                (
                    "Temperature",
                    f"{temp_val:.1f} °C" if temp_val is not None else "—",
                    f"Feels like {feels_val:.1f} °C" if feels_val is not None else "Unavailable",
                    TEAL,
                ),
                (
                    "Relative Humidity",
                    f"{hum_val:.0f}%" if hum_val is not None else "—",
                    weather_desc,
                    "#3B82F6",
                ),
                (
                    "Wind Speed",
                    f"{wind_val:.1f} km/h" if wind_val is not None else "—",
                    f"Pressure {pressure_val:.0f} hPa" if pressure_val is not None else "Unavailable",
                    "#6366F1",
                ),
                (
                    "Precipitation",
                    f"{rain_val:.1f} mm" if rain_val is not None else "—",
                    f"Cloud cover {cw.get('cloud_cover', '—')}%" if cw.get("cloud_cover") is not None else "Unavailable",
                    "#0EA5E9",
                ),
                (
                    "Air Quality (US AQI)",
                    f"{int(round(aqi_val))}" if aqi_val is not None else "—",
                    f"PM2.5: {pm25_val:.1f} µg/m³" if pm25_val is not None else "Air Quality API unavailable",
                    AMBER,
                ),
            ],
            cols=5,
            compact=True,
        )

        meta_left, meta_right = st.columns([2.2, 1], vertical_alignment="center")
        with meta_left:
            st.caption(
                f"Source: **Open-Meteo Weather & Air Quality API** (`open-meteo.com`) · "
                f"API observation: `{rt.get('observation_time') or '—'}` ({rt.get('timezone')}) · "
                f"Last fetched: `{rt['fetched_at_display']}`"
            )
        with meta_right:
            if aqi_val is not None:
                with st.container(horizontal=True, horizontal_alignment="right"):
                    st.badge(f"AQI: {aqi_label}", icon=":material/air:", color=aqi_color)

        rt_tab1, rt_tab2, rt_tab3, rt_tab4 = st.tabs(
            [
                "48-Hour Weather Trend",
                "Air Quality (PM2.5 & AQI)",
                "Regional Comparison",
                "7-Day Forecast & Export",
            ]
        )

        with rt_tab1:
            hdf = rt.get("hourly_weather", pd.DataFrame())
            if hdf.empty:
                st.info("Hourly weather data is unavailable for this location.")
            else:
                metric_choice = st.segmented_control(
                    "Select weather variable",
                    options=[
                        "Temperature (°C)",
                        "Humidity (%)",
                        "Precipitation (mm)",
                        "Wind Speed (km/h)",
                    ],
                    default="Temperature (°C)",
                    key="ni_rt_weather_var",
                )
                chosen_var = metric_choice or "Temperature (°C)"
                chart_w = (
                    alt.Chart(hdf)
                    .mark_line(point=True, strokeWidth=2.5)
                    .encode(
                        x=alt.X("Time:T", title=f"Local time ({rt.get('timezone')})"),
                        y=alt.Y(f"{chosen_var}:Q", title=chosen_var),
                        color=alt.Color(
                            "Time Period:N",
                            scale=alt.Scale(
                                domain=["Historical (Past 24h)", "Forecast (Next 24h)"],
                                range=[NAVY, TEAL],
                            ),
                            legend=alt.Legend(orient="top", title="Data Type"),
                        ),
                        tooltip=[
                            alt.Tooltip("Time:T", title="Time", format="%d %b %H:%M"),
                            alt.Tooltip("Time Period:N", title="Type"),
                            alt.Tooltip(f"{chosen_var}:Q", title=chosen_var, format=".2f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(
                    chart_w,
                    width="stretch",
                    alt=f"48-hour {chosen_var} trend for {primary_loc_name}",
                )

                summary_w = compute_timeseries_summary(
                    hdf,
                    ["Temperature (°C)", "Humidity (%)", "Precipitation (mm)", "Wind Speed (km/h)"],
                )
                if not summary_w.empty:
                    st.caption(
                        f"Dynamically calculated statistics across {len(hdf)} hourly observations (24h historical + 24h forecast):"
                    )
                    st.dataframe(
                        summary_w,
                        width="stretch",
                        hide_index=True,
                        alt="Dynamic statistical summary table of hourly weather observations",
                    )

        with rt_tab2:
            aqdf = rt.get("hourly_aq", pd.DataFrame())
            if not rt.get("aq_ok") or aqdf.empty:
                st.warning(
                    rt.get("aq_error") or "Air quality data is unavailable for this location."
                )
            else:
                _render_kpi_grid(
                    [
                        ("PM2.5", f"{caq['pm2_5']:.1f} µg/m³" if caq.get("pm2_5") is not None else "—", "", TEAL),
                        ("PM10", f"{caq['pm10']:.1f} µg/m³" if caq.get("pm10") is not None else "—", "", "#3B82F6"),
                        ("Ozone (O₃)", f"{caq['ozone']:.1f} µg/m³" if caq.get("ozone") is not None else "—", "", "#6366F1"),
                        ("NO₂", f"{caq['nitrogen_dioxide']:.1f} µg/m³" if caq.get("nitrogen_dioxide") is not None else "—", "", AMBER),
                        ("CO", f"{caq['carbon_monoxide']:.0f} µg/m³" if caq.get("carbon_monoxide") is not None else "—", "", NAVY),
                    ],
                    cols=5,
                    compact=True,
                )

                aq_var = st.segmented_control(
                    "Select air quality indicator",
                    options=["PM2.5 (µg/m³)", "PM10 (µg/m³)", "US AQI"],
                    default="PM2.5 (µg/m³)",
                    key="ni_rt_aq_var",
                )
                chosen_aq = aq_var or "PM2.5 (µg/m³)"
                chart_aq = (
                    alt.Chart(aqdf)
                    .mark_area(line={"color": TEAL}, opacity=0.25)
                    .encode(
                        x=alt.X("Time:T", title=f"Local time ({rt.get('timezone')})"),
                        y=alt.Y(f"{chosen_aq}:Q", title=chosen_aq),
                        color=alt.Color(
                            "Time Period:N",
                            scale=alt.Scale(
                                domain=["Historical (Past 24h)", "Forecast (Next 24h)"],
                                range=[NAVY, AMBER],
                            ),
                            legend=alt.Legend(orient="top", title="Data Type"),
                        ),
                        tooltip=[
                            alt.Tooltip("Time:T", title="Time", format="%d %b %H:%M"),
                            alt.Tooltip("Time Period:N", title="Type"),
                            alt.Tooltip(f"{chosen_aq}:Q", title=chosen_aq, format=".1f"),
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(
                    chart_aq,
                    width="stretch",
                    alt=f"48-hour air quality trend for {chosen_aq} in {primary_loc_name}",
                )
                summary_aq = compute_timeseries_summary(
                    aqdf, ["PM2.5 (µg/m³)", "PM10 (µg/m³)", "US AQI"]
                )
                if not summary_aq.empty:
                    st.dataframe(
                        summary_aq,
                        width="stretch",
                        hide_index=True,
                        alt="Statistical summary of hourly air quality indicators",
                    )

        with rt_tab3:
            comp_df, comp_err = fetch_regional_comparison(
                primary_loc_name,
                active_loc.get("province", "Unavailable"),
                active_loc["lat"],
                active_loc["lon"],
                refresh_nonce=st.session_state["ni_realtime_nonce"],
            )
            if comp_err or comp_df.empty:
                st.warning(comp_err or "Regional comparison is currently unavailable.")
            else:
                comp_metric = st.segmented_control(
                    "Compare live metric across cities",
                    options=["Temperature (°C)", "Humidity (%)", "PM2.5 (µg/m³)", "US AQI"],
                    default="Temperature (°C)",
                    key="ni_rt_comp_var",
                )
                chosen_comp = comp_metric or "Temperature (°C)"
                plot_comp = comp_df.dropna(subset=[chosen_comp]).copy()
                if not plot_comp.empty:
                    bar_chart = (
                        alt.Chart(plot_comp)
                        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                        .encode(
                            y=alt.Y("City / Regency:N", sort="-x", title=None),
                            x=alt.X(f"{chosen_comp}:Q", title=chosen_comp),
                            color=alt.condition(
                                alt.datum["Selected"] == True,  # noqa: E712
                                alt.value(AMBER),
                                alt.value(TEAL),
                            ),
                            tooltip=["City / Regency:N", "Province:N", f"{chosen_comp}:Q", "Condition:N"],
                        )
                        .properties(height=240)
                    )
                    st.altair_chart(
                        bar_chart,
                        width="stretch",
                        alt=f"Live regional comparison of {chosen_comp} for {primary_loc_name} and benchmark Indonesian cities",
                    )

                    vals = pd.to_numeric(plot_comp[chosen_comp], errors="coerce").dropna()
                    _render_kpi_grid(
                        [
                            ("Locations Compared", f"{len(vals)}", "", NAVY),
                            ("Regional Mean", f"{vals.mean():.2f}", "", TEAL),
                            ("Minimum", f"{vals.min():.2f}", "", "#3B82F6"),
                            ("Maximum", f"{vals.max():.2f}", "", AMBER),
                        ],
                        cols=4,
                        compact=True,
                    )

                display_comp = comp_df.drop(columns=["Selected"])
                st.dataframe(
                    display_comp,
                    width="stretch",
                    hide_index=True,
                    alt="Live weather and air quality comparison table across Indonesian cities",
                )

        with rt_tab4:
            ddf = rt.get("daily_weather", pd.DataFrame())
            if ddf.empty:
                st.info("7-day daily forecast is unavailable.")
            else:
                st.caption(
                    "7-day forecast from Open-Meteo Forecast API (forward forecast, distinct from historical observations)."
                )
                st.dataframe(
                    ddf,
                    width="stretch",
                    hide_index=True,
                    alt="7-day weather forecast table from Open-Meteo",
                )
                hdf = rt.get("hourly_weather", pd.DataFrame())
                if not hdf.empty:
                    csv_bytes = hdf.to_csv(index=False).encode("utf-8")
                    safe_loc = primary_loc_name.lower().replace(" ", "_").replace("/", "_")
                    st.download_button(
                        "Download 48-Hour Real-Time Dataset (CSV)",
                        data=csv_bytes,
                        file_name=f"nusainsight_realtime_{safe_loc}.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )

    return rt


# ---------------------------------------------------------------------------
# Main Home Dashboard Entrypoint
# ---------------------------------------------------------------------------
def render_home_dashboard(load_dataset, dataset_descriptions, dataset_tasks, analyze_sentiment):
    """Render NusaInsight Home with non-truncating KPIs, live status row, and real-time data."""
    _ = (dataset_descriptions, analyze_sentiment)

    db = _read_database_summary()
    merged_tasks = dict(dataset_tasks)
    custom_catalog = get_custom_dataset_catalog()
    custom_names: set[str] = set()
    for item in custom_catalog:
        if item.get("name"):
            merged_tasks[item["name"]] = item.get("task", "Custom")
            custom_names.add(item["name"])

    dataset_names = list(merged_tasks.keys())
    builtin_count = len(dataset_tasks)
    custom_count = len(custom_names)
    total_model_choices, unique_algo_families = get_algorithm_counts()

    # ------------------------------------------------------------------
    # HERO BANNER
    # ------------------------------------------------------------------
    st.markdown(
        """
        <div class="ni-hero">
          <div class="ni-hero-kicker">NUSAINSIGHT · AI &amp; DATA SCIENCE PLATFORM</div>
          <div class="ni-hero-title">Explore data. Find insight.</div>
          <p class="ni-hero-subtitle">
            An integrated workspace to monitor location-based real-time data, explore benchmark
            and custom datasets, build Machine Learning and Deep Learning models, and collaborate
            with the community.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # PLATFORM SUMMARY KPIs (4 Full-Visibility Centered Equal-Height Cards)
    # ------------------------------------------------------------------
    dataset_note = (
        f"{builtin_count} built-in + {custom_count} custom + 1 Real-Time API"
        if custom_count
        else f"{builtin_count} built-in (sklearn & UCI) + 1 Real-Time API"
    )
    doc_value = f"{db['document_count']:,}" if db["document_count"] is not None else "—"
    doc_note = (
        f"{db['collection_count']} active collections in MongoDB Atlas"
        if db["connected"]
        else f"MongoDB Atlas: {db['mongo_status']}"
    )
    comment_value = f"{db['comment_count']:,}" if db["comment_count"] is not None else "—"
    comment_note = (
        f"Model retraining logs: {db['training_count']:,}"
        if db["training_count"] is not None
        else "Stored in community_posts collection"
    )
    _render_kpi_grid(
        [
            ("Dataset Catalog", f"{len(dataset_names) + 1}", dataset_note, TEAL),
            (
                "Model Options",
                f"{total_model_choices}",
                f"{unique_algo_families} algorithms across ML & Deep Learning",
                "#3B82F6",
            ),
            ("MongoDB Records", doc_value, doc_note, "#16A34A"),
            ("Community Comments", comment_value, comment_note, AMBER),
        ],
        cols=4,
        compact=False,
    )

    st.space("small")

    # ------------------------------------------------------------------
    # LOCATION-BASED REAL-TIME DATASET
    # ------------------------------------------------------------------
    rt_status = _render_realtime_location_section()

    st.space("small")

    # ------------------------------------------------------------------
    # DEDICATED SYSTEM STATUS SECTION (4 Uniform Equal-Height Service Cards)
    # ------------------------------------------------------------------
    with st.container(border=True):
        st.subheader("System Status", anchor=False, icon=":material/monitor_heart:")
        st.caption(
            "Live service availability detected automatically using cached server-side checks."
        )

        groq_key = read_secret("GROQ_API_KEY") or read_secret("groq_api_key")
        groq_model = read_secret("GROQ_MODEL", "openai/gpt-oss-120b") or "openai/gpt-oss-120b"
        key_fp = (
            hashlib.sha256(f"{groq_key}:{groq_model}".encode("utf-8")).hexdigest()
            if groq_key
            else "missing"
        )
        groq_label, groq_ok, groq_detail = _check_groq_status_cached(
            groq_key, key_fp, groq_model
        )
        om_ok = bool(rt_status.get("ok"))

        _render_system_status_grid(
            [
                (
                    "MongoDB Atlas",
                    db["mongo_status"],
                    db["connected"],
                    f"Database: {db['database_name']}" if db["connected"] else (db["hint"] or "Check Atlas configuration."),
                ),
                (
                    "Open-Meteo Public API",
                    "Active" if om_ok else "Unavailable",
                    om_ok,
                    f"Last checked: {rt_status.get('fetched_at_display', '—')}",
                ),
                (
                    "Groq AI",
                    groq_label,
                    groq_ok,
                    groq_detail,
                ),
                (
                    "Streamlit Runtime",
                    "Active",
                    True,
                    f"Application server running Streamlit v{st.__version__}",
                ),
            ]
        )

    st.space("small")

    # ------------------------------------------------------------------
    # BALANCED 2-PANEL ROW: QUICK ML CATALOG EXPLORER & RECENT ACTIVITY
    # ------------------------------------------------------------------
    explore_col, recent_col = st.columns([1.35, 1.0], gap="medium")

    with explore_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Quick ML Catalog Explorer", anchor=False, icon=":material/scatter_plot:")
            default_index = dataset_names.index("Iris") if "Iris" in dataset_names else 0
            selected_dataset = st.selectbox(
                "Dataset (Static / Historical / Custom)",
                dataset_names,
                index=default_index,
                key="ni_home_dataset",
            )
            if selected_dataset in custom_names:
                st.badge("Custom Dataset (MongoDB)", icon=":material/cloud_done:", color="violet")
            elif "(UCI)" in selected_dataset or selected_dataset == "California Housing":
                st.badge("Historical Dataset", icon=":material/history:", color="blue")
            else:
                st.badge("Static / Benchmark Dataset", icon=":material/inventory_2:", color="gray")

            frame = None
            features: list[str] = []
            try:
                frame, features, _ = load_dataset(selected_dataset)
            except Exception as exc:
                st.error(f"Could not load dataset ({type(exc).__name__}).")

            if frame is not None:
                numeric_features = [
                    name
                    for name in features
                    if name in frame.columns and pd.api.types.is_numeric_dtype(frame[name])
                ]
                if len(numeric_features) >= 2:
                    x_col, y_col = st.columns(2, gap="small")
                    with x_col:
                        x_feature = st.selectbox(
                            "X Axis",
                            numeric_features,
                            index=0,
                            key=f"ni_home_x_{selected_dataset}",
                        )
                    with y_col:
                        y_feature = st.selectbox(
                            "Y Axis",
                            numeric_features,
                            index=1,
                            key=f"ni_home_y_{selected_dataset}",
                        )

                    plot_cols = [x_feature, y_feature]
                    if "class_name" in frame.columns:
                        plot_cols.append("class_name")
                    plot_df = frame[plot_cols].dropna().copy()
                    sampled_note = ""
                    if len(plot_df) > 3000:
                        plot_df = plot_df.sample(n=3000, random_state=42)
                        sampled_note = f" (random sample of 3,000 from {len(frame):,} rows)"

                    encode_kwargs: dict[str, Any] = {
                        "x": alt.X(f"{x_feature}:Q", title=x_feature),
                        "y": alt.Y(f"{y_feature}:Q", title=y_feature),
                        "tooltip": [x_feature, y_feature]
                        + (["class_name"] if "class_name" in plot_df.columns else []),
                    }
                    if "class_name" in plot_df.columns:
                        encode_kwargs["color"] = alt.Color(
                            "class_name:N",
                            legend=alt.Legend(orient="bottom", title="Class"),
                        )

                    scatter = (
                        alt.Chart(plot_df)
                        .mark_circle(size=44, opacity=0.75)
                        .encode(**encode_kwargs)
                        .properties(height=270)
                    )
                    st.altair_chart(
                        scatter,
                        width="stretch",
                        alt=f"Scatter plot of {x_feature} versus {y_feature} for {selected_dataset}",
                    )
                    st.caption(
                        f"Dataset: **{selected_dataset}** · {len(frame):,} rows · "
                        f"{len(features)} features{sampled_note}"
                    )
                else:
                    st.info("This dataset requires at least two numeric features for a scatter plot.")

    with recent_col:
        with st.container(border=True, height="stretch"):
            st.subheader("Recent Activity", anchor=False, icon=":material/history:")
            st.caption("Periodically updated from MongoDB Atlas (UTC+7 display).")

            if not db["recent"]:
                st.info(
                    "No activity recorded in MongoDB Atlas yet. Community comments, CSV uploads, "
                    "and model retraining runs will appear here automatically."
                )
            else:
                type_icons = {"Comment": "💬", "Training": "🧠", "Upload": "📁"}
                for event in db["recent"][:5]:
                    icon_char = type_icons.get(event.get("type", ""), "•")
                    time_label = format_timestamp_wib(event.get("date"))
                    st.markdown(
                        f"""
                        <div class="ni-event">
                          <div class="ni-event-icon">{icon_char}</div>
                          <div>
                            <div class="ni-event-title">{html.escape(str(event['title'])[:60])}</div>
                            <div class="ni-event-detail">{html.escape(str(event['detail'])[:95])}</div>
                            <div class="ni-event-time">{html.escape(time_label)}</div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            act_df = db.get("activity_7d", pd.DataFrame())
            if not act_df.empty and int(act_df[["Comments", "Model Training"]].sum().sum()) > 0:
                st.caption("7-day platform activity")
                melted = act_df.melt(
                    id_vars="Day",
                    value_vars=["Comments", "Model Training"],
                    var_name="Activity",
                    value_name="Count",
                )
                act_chart = (
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Day:N", sort=list(act_df["Day"]), title=None),
                        y=alt.Y("Count:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color(
                            "Activity:N",
                            scale=alt.Scale(range=[TEAL, "#6488A0"]),
                            legend=alt.Legend(orient="bottom", title=None),
                        ),
                        tooltip=["Day:N", "Activity:N", "Count:Q"],
                    )
                    .properties(height=165)
                )
                st.altair_chart(
                    act_chart,
                    width="stretch",
                    alt="Bar chart of community comments and model retraining activity over the past 7 days",
                )

    st.caption(
        "NusaInsight · Distinguishes Real-Time data (Open-Meteo API), Periodically Updated records "
        "(MongoDB Atlas), and Static / Historical benchmark datasets (scikit-learn & UCI). "
        "Unavailable data is never replaced with simulated values."
    )
