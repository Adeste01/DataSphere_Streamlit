"""Location-based real-time environmental and air-quality dataset service for NusaInsight.

Data providers (verifiable public APIs, no API key required):
- Open-Meteo Weather Forecast API: https://api.open-meteo.com/v1/forecast
- Open-Meteo Air Quality API: https://air-quality-api.open-meteo.com/v1/air-quality
- Open-Meteo Geocoding API: https://geocoding-api.open-meteo.com/v1/search
- BigDataCloud Reverse Geocode API / OpenStreetMap Nominatim (for browser GPS labels)

Primary location convention:
- Uses a single primary administrative reference: `City / Regency` (`city_regency`),
  paired with `Province` and `Country`, matching Indonesian Kota/Kabupaten and global cities
  without redundant duplicate location boxes.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import requests
import streamlit as st

from data_utils import WIB_TZ, utc_now


REQUEST_TIMEOUT = 10
OPEN_METEO_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
BIGDATACLOUD_REVERSE_URL = "https://api.bigdatacloud.net/data/reverse-geocode-client"
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"

HTTP_HEADERS = {
    "User-Agent": "NusaInsight-Streamlit-Academic-App/1.0 (Universitas Kristen Satya Wacana)",
    "Accept": "application/json",
}


# ---------------------------------------------------------------------------
# Curated Indonesian Administrative Locations (Primary: City / Regency)
# ---------------------------------------------------------------------------
INDONESIAN_LOCATIONS: list[dict[str, Any]] = [
    {"label": "Kota Salatiga, Central Java", "city_regency": "Kota Salatiga", "province": "Central Java", "country": "Indonesia", "lat": -7.3305, "lon": 110.5084, "tz": "Asia/Jakarta"},
    {"label": "Kota Semarang, Central Java", "city_regency": "Kota Semarang", "province": "Central Java", "country": "Indonesia", "lat": -6.9667, "lon": 110.4167, "tz": "Asia/Jakarta"},
    {"label": "Kota Surakarta (Solo), Central Java", "city_regency": "Kota Surakarta", "province": "Central Java", "country": "Indonesia", "lat": -7.5755, "lon": 110.8243, "tz": "Asia/Jakarta"},
    {"label": "Kota Magelang, Central Java", "city_regency": "Kota Magelang", "province": "Central Java", "country": "Indonesia", "lat": -7.4797, "lon": 110.2177, "tz": "Asia/Jakarta"},
    {"label": "Central Jakarta, DKI Jakarta", "city_regency": "Central Jakarta", "province": "DKI Jakarta", "country": "Indonesia", "lat": -6.1862, "lon": 106.8341, "tz": "Asia/Jakarta"},
    {"label": "South Jakarta, DKI Jakarta", "city_regency": "South Jakarta", "province": "DKI Jakarta", "country": "Indonesia", "lat": -6.2615, "lon": 106.8106, "tz": "Asia/Jakarta"},
    {"label": "Kota Bandung, West Java", "city_regency": "Kota Bandung", "province": "West Java", "country": "Indonesia", "lat": -6.9175, "lon": 107.6191, "tz": "Asia/Jakarta"},
    {"label": "Kota Bogor, West Java", "city_regency": "Kota Bogor", "province": "West Java", "country": "Indonesia", "lat": -6.5971, "lon": 106.8060, "tz": "Asia/Jakarta"},
    {"label": "Kota Bekasi, West Java", "city_regency": "Kota Bekasi", "province": "West Java", "country": "Indonesia", "lat": -6.2383, "lon": 106.9756, "tz": "Asia/Jakarta"},
    {"label": "Kota Tangerang, Banten", "city_regency": "Kota Tangerang", "province": "Banten", "country": "Indonesia", "lat": -6.1783, "lon": 106.6319, "tz": "Asia/Jakarta"},
    {"label": "Kota Yogyakarta, DI Yogyakarta", "city_regency": "Kota Yogyakarta", "province": "DI Yogyakarta", "country": "Indonesia", "lat": -7.7956, "lon": 110.3695, "tz": "Asia/Jakarta"},
    {"label": "Kabupaten Sleman, DI Yogyakarta", "city_regency": "Kabupaten Sleman", "province": "DI Yogyakarta", "country": "Indonesia", "lat": -7.7160, "lon": 110.3556, "tz": "Asia/Jakarta"},
    {"label": "Kota Surabaya, East Java", "city_regency": "Kota Surabaya", "province": "East Java", "country": "Indonesia", "lat": -7.2575, "lon": 112.7521, "tz": "Asia/Jakarta"},
    {"label": "Kota Malang, East Java", "city_regency": "Kota Malang", "province": "East Java", "country": "Indonesia", "lat": -7.9666, "lon": 112.6326, "tz": "Asia/Jakarta"},
    {"label": "Kota Denpasar, Bali", "city_regency": "Kota Denpasar", "province": "Bali", "country": "Indonesia", "lat": -8.6705, "lon": 115.2126, "tz": "Asia/Makassar"},
    {"label": "Kabupaten Badung, Bali", "city_regency": "Kabupaten Badung", "province": "Bali", "country": "Indonesia", "lat": -8.5819, "lon": 115.1771, "tz": "Asia/Makassar"},
    {"label": "Kota Medan, North Sumatra", "city_regency": "Kota Medan", "province": "North Sumatra", "country": "Indonesia", "lat": 3.5952, "lon": 98.6722, "tz": "Asia/Jakarta"},
    {"label": "Kota Banda Aceh, Aceh", "city_regency": "Kota Banda Aceh", "province": "Aceh", "country": "Indonesia", "lat": 5.5483, "lon": 95.3238, "tz": "Asia/Jakarta"},
    {"label": "Kota Padang, West Sumatra", "city_regency": "Kota Padang", "province": "West Sumatra", "country": "Indonesia", "lat": -0.9471, "lon": 100.4172, "tz": "Asia/Jakarta"},
    {"label": "Kota Pekanbaru, Riau", "city_regency": "Kota Pekanbaru", "province": "Riau", "country": "Indonesia", "lat": 0.5071, "lon": 101.4478, "tz": "Asia/Jakarta"},
    {"label": "Kota Batam, Riau Islands", "city_regency": "Kota Batam", "province": "Riau Islands", "country": "Indonesia", "lat": 1.0456, "lon": 104.0305, "tz": "Asia/Jakarta"},
    {"label": "Kota Palembang, South Sumatra", "city_regency": "Kota Palembang", "province": "South Sumatra", "country": "Indonesia", "lat": -2.9761, "lon": 104.7754, "tz": "Asia/Jakarta"},
    {"label": "Kota Bandar Lampung, Lampung", "city_regency": "Kota Bandar Lampung", "province": "Lampung", "country": "Indonesia", "lat": -5.4292, "lon": 105.2610, "tz": "Asia/Jakarta"},
    {"label": "Kota Pontianak, West Kalimantan", "city_regency": "Kota Pontianak", "province": "West Kalimantan", "country": "Indonesia", "lat": -0.0263, "lon": 109.3425, "tz": "Asia/Jakarta"},
    {"label": "Kota Banjarmasin, South Kalimantan", "city_regency": "Kota Banjarmasin", "province": "South Kalimantan", "country": "Indonesia", "lat": -3.3186, "lon": 114.5944, "tz": "Asia/Makassar"},
    {"label": "Kota Balikpapan, East Kalimantan", "city_regency": "Kota Balikpapan", "province": "East Kalimantan", "country": "Indonesia", "lat": -1.2379, "lon": 116.8529, "tz": "Asia/Makassar"},
    {"label": "Kota Samarinda, East Kalimantan", "city_regency": "Kota Samarinda", "province": "East Kalimantan", "country": "Indonesia", "lat": -0.5022, "lon": 117.1536, "tz": "Asia/Makassar"},
    {"label": "Kota Makassar, South Sulawesi", "city_regency": "Kota Makassar", "province": "South Sulawesi", "country": "Indonesia", "lat": -5.1477, "lon": 119.4327, "tz": "Asia/Makassar"},
    {"label": "Kota Manado, North Sulawesi", "city_regency": "Kota Manado", "province": "North Sulawesi", "country": "Indonesia", "lat": 1.4748, "lon": 124.8421, "tz": "Asia/Makassar"},
    {"label": "Kota Mataram, West Nusa Tenggara", "city_regency": "Kota Mataram", "province": "West Nusa Tenggara", "country": "Indonesia", "lat": -8.5833, "lon": 116.1167, "tz": "Asia/Makassar"},
    {"label": "Kota Kupang, East Nusa Tenggara", "city_regency": "Kota Kupang", "province": "East Nusa Tenggara", "country": "Indonesia", "lat": -10.1772, "lon": 123.6070, "tz": "Asia/Makassar"},
    {"label": "Kota Ambon, Maluku", "city_regency": "Kota Ambon", "province": "Maluku", "country": "Indonesia", "lat": -3.6954, "lon": 128.1814, "tz": "Asia/Jayapura"},
    {"label": "Kota Jayapura, Papua", "city_regency": "Kota Jayapura", "province": "Papua", "country": "Indonesia", "lat": -2.5916, "lon": 140.6690, "tz": "Asia/Jayapura"},
]

BENCHMARK_COMPARISON_LABELS = [
    "Central Jakarta, DKI Jakarta",
    "Kota Bandung, West Java",
    "Kota Surabaya, East Java",
    "Kota Denpasar, Bali",
    "Kota Makassar, South Sulawesi",
    "Kota Medan, North Sumatra",
]

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Light rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Light snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def describe_weather_code(code: Any) -> str:
    try:
        return WMO_WEATHER_CODES.get(int(code), f"WMO code {code}")
    except Exception:
        return "Unknown"


def interpret_us_aqi(aqi: Any) -> tuple[str, str]:
    """Return (category_label, streamlit_badge_color) for official US EPA AQI."""
    try:
        val = float(aqi)
    except Exception:
        return "Unavailable", "gray"
    if val <= 50:
        return "Good (0–50)", "green"
    if val <= 100:
        return "Moderate (51–100)", "blue"
    if val <= 150:
        return "Unhealthy for Sensitive Groups (101–150)", "orange"
    if val <= 200:
        return "Unhealthy (151–200)", "red"
    if val <= 300:
        return "Very Unhealthy (201–300)", "violet"
    return "Hazardous (>300)", "red"


# ---------------------------------------------------------------------------
# Opt-in Browser Geolocation (Streamlit Custom Component v2)
# ---------------------------------------------------------------------------
_GEO_HTML = """
<div class="ni-geo-wrap">
  <button id="ni-geo-btn" type="button" class="ni-geo-btn">
    <span class="ni-geo-icon" aria-hidden="true">&#128205;</span>
    <span id="ni-geo-label">Detect My Location (Browser GPS)</span>
  </button>
  <span id="ni-geo-status" class="ni-geo-status" role="status" aria-live="polite"></span>
</div>
"""

_GEO_CSS = """
.ni-geo-wrap {
  display: flex;
  flex-direction: column;
  gap: 4px;
  width: 100%;
  font-family: var(--st-font, system-ui, -apple-system, sans-serif);
}
.ni-geo-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  width: 100%;
  height: 38.4px;
  padding: 0 0.9rem;
  border-radius: var(--st-button-radius, 8px);
  border: 1px solid var(--st-primary-color, #0F766E);
  background: var(--st-primary-color, #0F766E);
  color: #ffffff;
  font-size: 0.875rem;
  font-weight: 600;
  cursor: pointer;
  transition: opacity 0.15s ease;
  box-sizing: border-box;
}
.ni-geo-btn:hover:not(:disabled) {
  opacity: 0.92;
}
.ni-geo-btn:disabled {
  opacity: 0.65;
  cursor: wait;
}
.ni-geo-status {
  font-size: 0.76rem;
  color: var(--st-text-color, #475569);
  opacity: 0.82;
  min-height: 0.9em;
}
"""

_GEO_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const btn = parentElement.querySelector("#ni-geo-btn");
  const label = parentElement.querySelector("#ni-geo-label");
  const status = parentElement.querySelector("#ni-geo-status");
  if (!btn || !label || !status) return;

  const idleText = (data && data.buttonLabel) || "Detect My Location (Browser GPS)";
  label.textContent = idleText;

  btn.onclick = () => {
    if (!navigator.geolocation) {
      status.textContent = "Your browser does not support the Geolocation API.";
      setTriggerValue("geo_result", {
        status: "unsupported",
        message: "Your browser does not support the Geolocation API.",
        ts: Date.now()
      });
      return;
    }

    btn.disabled = true;
    label.textContent = "Requesting permission...";
    status.textContent = "Approve the location request in your browser.";

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        btn.disabled = false;
        label.textContent = idleText;
        status.textContent = "Coordinates received from browser.";
        setTriggerValue("geo_result", {
          status: "ok",
          lat: Number(pos.coords.latitude),
          lon: Number(pos.coords.longitude),
          accuracy: Number(pos.coords.accuracy || 0),
          ts: Date.now()
        });
      },
      (err) => {
        btn.disabled = false;
        label.textContent = idleText;
        let codeName = "unavailable";
        let msg = "Location could not be detected. Please select a location manually.";
        if (err && err.code === 1) {
          codeName = "denied";
          msg = "Location permission was denied. Please choose a location manually.";
        } else if (err && err.code === 3) {
          codeName = "timeout";
          msg = "Location request timed out. Please choose a location manually.";
        }
        status.textContent = msg;
        setTriggerValue("geo_result", {
          status: codeName,
          message: msg,
          ts: Date.now()
        });
      },
      { enableHighAccuracy: false, timeout: 10000, maximumAge: 300000 }
    );
  };

  return () => {
    btn.onclick = null;
  };
}
"""

_GEO_COMPONENT = None
if hasattr(st, "components") and hasattr(st.components, "v2"):
    _GEO_COMPONENT = st.components.v2.component(
        "nusainsight_browser_geolocation",
        html=_GEO_HTML,
        css=_GEO_CSS,
        js=_GEO_JS,
    )


def render_browser_geolocation_button(key: str = "ni_geo_component") -> dict[str, Any] | None:
    """Mount the opt-in browser geolocation trigger and return its latest event dict if fired."""
    if _GEO_COMPONENT is None:
        return None
    result = _GEO_COMPONENT(
        key=key,
        data={"buttonLabel": "Detect My Location (Browser GPS)"},
        on_geo_result_change=lambda: None,
    )
    return getattr(result, "geo_result", None)


# ---------------------------------------------------------------------------
# Geocoding & Reverse Geocoding (Verifiable Public APIs)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def search_locations_open_meteo(query: str) -> tuple[list[dict[str, Any]], str | None]:
    """Search Indonesian and global locations via Open-Meteo Geocoding API."""
    clean = query.strip()
    if len(clean) < 2:
        return [], None
    try:
        resp = requests.get(
            OPEN_METEO_GEOCODE_URL,
            params={"name": clean, "count": 8, "language": "en", "format": "json"},
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
        results: list[dict[str, Any]] = []
        for item in payload.get("results") or []:
            city = str(item.get("name") or "").strip()
            admin2 = str(item.get("admin2") or "").strip()
            city_regency = city or admin2 or "Unavailable"
            province = str(item.get("admin1") or "Unavailable").strip()
            country = str(item.get("country") or "Unavailable").strip()
            label_parts = [
                p for p in [city_regency, province if province != "Unavailable" else "", country] if p
            ]
            results.append(
                {
                    "label": ", ".join(label_parts),
                    "city_regency": city_regency,
                    "province": province,
                    "country": country,
                    "lat": float(item["latitude"]),
                    "lon": float(item["longitude"]),
                    "tz": str(item.get("timezone") or "auto"),
                    "source": "Manual Search (Open-Meteo Geocoding)",
                }
            )
        return results, None
    except requests.Timeout:
        return [], "Location search timed out. Use the quick list or try again."
    except requests.RequestException as exc:
        return [], f"Location search service is unreachable ({type(exc).__name__})."
    except Exception as exc:
        return [], f"Failed to parse location search results ({type(exc).__name__})."


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def reverse_geocode_coordinates(lat: float, lon: float) -> dict[str, Any]:
    """Resolve browser GPS coordinates to City / Regency, Province, and Country."""
    lat_r = round(float(lat), 4)
    lon_r = round(float(lon), 4)

    # 1. Primary: BigDataCloud free client reverse geocoding API
    try:
        resp = requests.get(
            BIGDATACLOUD_REVERSE_URL,
            params={"latitude": lat_r, "longitude": lon_r, "localityLanguage": "en"},
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        admin_items = (data.get("localityInfo") or {}).get("administrative") or []
        regency = ""
        for entry in admin_items:
            level = entry.get("adminLevel")
            name = str(entry.get("name") or "").strip()
            if level in (5, 6) and name:
                regency = name
                break
        city = str(data.get("city") or data.get("locality") or "").strip()
        city_regency = regency or city
        province = str(data.get("principalSubdivision") or "").strip()
        country = str(data.get("countryName") or "").strip()
        if city_regency or province or country:
            return {
                "label": ", ".join(p for p in [city_regency, province, country] if p),
                "city_regency": city_regency or "Unavailable",
                "province": province or "Unavailable",
                "country": country or "Unavailable",
                "lat": lat_r,
                "lon": lon_r,
                "tz": "auto",
                "source": "Browser GPS (Reverse Geocode: BigDataCloud)",
            }
    except Exception:
        pass

    # 2. Secondary fallback: OpenStreetMap Nominatim
    try:
        resp = requests.get(
            NOMINATIM_REVERSE_URL,
            params={
                "format": "jsonv2",
                "lat": lat_r,
                "lon": lon_r,
                "zoom": 10,
                "accept-language": "en",
            },
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        addr = resp.json().get("address") or {}
        city_regency = str(
            addr.get("county")
            or addr.get("city")
            or addr.get("town")
            or addr.get("municipality")
            or addr.get("village")
            or ""
        ).strip()
        province = str(addr.get("state") or addr.get("region") or "").strip()
        country = str(addr.get("country") or "").strip()
        if city_regency or province or country:
            return {
                "label": ", ".join(p for p in [city_regency, province, country] if p),
                "city_regency": city_regency or "Unavailable",
                "province": province or "Unavailable",
                "country": country or "Unavailable",
                "lat": lat_r,
                "lon": lon_r,
                "tz": "auto",
                "source": "Browser GPS (Reverse Geocode: OpenStreetMap Nominatim)",
            }
    except Exception:
        pass

    return {
        "label": f"Coordinates ({lat_r:.4f}, {lon_r:.4f})",
        "city_regency": "Unavailable (offline reverse geocode)",
        "province": "Unavailable",
        "country": "Unavailable",
        "lat": lat_r,
        "lon": lon_r,
        "tz": "auto",
        "source": "Browser GPS (Direct coordinates)",
    }


# ---------------------------------------------------------------------------
# Real-Time Environmental & Air Quality Fetching (Open-Meteo Public APIs)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, max_entries=64, show_spinner=False)
def fetch_realtime_location_dataset(
    lat: float,
    lon: float,
    refresh_nonce: int = 0,
) -> dict[str, Any]:
    """Fetch real-time weather, hourly/daily series, and air quality from Open-Meteo."""
    _ = refresh_nonce
    lat_r = round(float(lat), 4)
    lon_r = round(float(lon), 4)
    fetched_at = utc_now()

    result: dict[str, Any] = {
        "ok": False,
        "weather_ok": False,
        "aq_ok": False,
        "error": None,
        "aq_error": None,
        "fetched_at_utc": fetched_at,
        "fetched_at_display": fetched_at.astimezone(WIB_TZ).strftime("%d %b %Y · %H:%M:%S UTC+7"),
        "source_name": "Open-Meteo Weather & Air Quality Public API",
        "source_urls": [OPEN_METEO_WEATHER_URL, OPEN_METEO_AQ_URL],
        "timezone": "auto",
        "timezone_abbr": "",
        "elevation_m": None,
        "observation_time": None,
        "current_weather": {},
        "current_aq": {},
        "hourly_weather": pd.DataFrame(),
        "daily_weather": pd.DataFrame(),
        "hourly_aq": pd.DataFrame(),
    }

    try:
        weather_resp = requests.get(
            OPEN_METEO_WEATHER_URL,
            params={
                "latitude": lat_r,
                "longitude": lon_r,
                "current": (
                    "temperature_2m,relative_humidity_2m,apparent_temperature,"
                    "precipitation,rain,weather_code,cloud_cover,pressure_msl,"
                    "wind_speed_10m,wind_direction_10m,is_day"
                ),
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,wind_speed_10m_max"
                ),
                "past_hours": 24,
                "forecast_hours": 24,
                "forecast_days": 7,
                "timezone": "auto",
            },
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        weather_resp.raise_for_status()
        w_json = weather_resp.json()

        result["weather_ok"] = True
        result["ok"] = True
        result["timezone"] = str(w_json.get("timezone") or "auto")
        result["timezone_abbr"] = str(w_json.get("timezone_abbreviation") or "")
        result["elevation_m"] = w_json.get("elevation")

        current_w = w_json.get("current") or {}
        result["current_weather"] = current_w
        result["observation_time"] = current_w.get("time")

        hourly_w = w_json.get("hourly") or {}
        if hourly_w.get("time"):
            hdf = pd.DataFrame(
                {
                    "Time": pd.to_datetime(hourly_w["time"], errors="coerce"),
                    "Temperature (°C)": pd.to_numeric(hourly_w.get("temperature_2m"), errors="coerce"),
                    "Humidity (%)": pd.to_numeric(hourly_w.get("relative_humidity_2m"), errors="coerce"),
                    "Precipitation (mm)": pd.to_numeric(hourly_w.get("precipitation"), errors="coerce"),
                    "Wind Speed (km/h)": pd.to_numeric(hourly_w.get("wind_speed_10m"), errors="coerce"),
                }
            ).dropna(subset=["Time"])
            obs_ts = pd.to_datetime(current_w.get("time"), errors="coerce")
            if pd.notna(obs_ts):
                hdf["Time Period"] = hdf["Time"].apply(
                    lambda ts: "Historical (Past 24h)" if ts <= obs_ts else "Forecast (Next 24h)"
                )
            else:
                hdf["Time Period"] = "Observation / Forecast"
            result["hourly_weather"] = hdf.reset_index(drop=True)

        daily_w = w_json.get("daily") or {}
        if daily_w.get("time"):
            ddf = pd.DataFrame(
                {
                    "Date": daily_w["time"],
                    "Condition": [describe_weather_code(c) for c in daily_w.get("weather_code", [])],
                    "Min Temp (°C)": pd.to_numeric(daily_w.get("temperature_2m_min"), errors="coerce"),
                    "Max Temp (°C)": pd.to_numeric(daily_w.get("temperature_2m_max"), errors="coerce"),
                    "Precipitation Sum (mm)": pd.to_numeric(daily_w.get("precipitation_sum"), errors="coerce"),
                    "Max Wind (km/h)": pd.to_numeric(daily_w.get("wind_speed_10m_max"), errors="coerce"),
                }
            )
            result["daily_weather"] = ddf

    except requests.Timeout:
        result["error"] = "Request to Open-Meteo Weather API timed out (10s)."
    except requests.RequestException as exc:
        result["error"] = f"Unable to reach Open-Meteo Weather API ({type(exc).__name__})."
    except Exception as exc:
        result["error"] = f"Failed to parse real-time weather data ({type(exc).__name__})."

    try:
        aq_resp = requests.get(
            OPEN_METEO_AQ_URL,
            params={
                "latitude": lat_r,
                "longitude": lon_r,
                "current": "pm2_5,pm10,carbon_monoxide,nitrogen_dioxide,ozone,us_aqi,european_aqi",
                "hourly": "pm2_5,pm10,us_aqi",
                "past_hours": 24,
                "forecast_hours": 24,
                "timezone": "auto",
            },
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        aq_resp.raise_for_status()
        aq_json = aq_resp.json()
        result["aq_ok"] = True
        result["ok"] = True
        current_aq = aq_json.get("current") or {}
        result["current_aq"] = current_aq
        if not result["observation_time"]:
            result["observation_time"] = current_aq.get("time")

        hourly_aq = aq_json.get("hourly") or {}
        if hourly_aq.get("time"):
            aqdf = pd.DataFrame(
                {
                    "Time": pd.to_datetime(hourly_aq["time"], errors="coerce"),
                    "PM2.5 (µg/m³)": pd.to_numeric(hourly_aq.get("pm2_5"), errors="coerce"),
                    "PM10 (µg/m³)": pd.to_numeric(hourly_aq.get("pm10"), errors="coerce"),
                    "US AQI": pd.to_numeric(hourly_aq.get("us_aqi"), errors="coerce"),
                }
            ).dropna(subset=["Time"])
            obs_aq = pd.to_datetime(current_aq.get("time"), errors="coerce")
            if pd.notna(obs_aq):
                aqdf["Time Period"] = aqdf["Time"].apply(
                    lambda ts: "Historical (Past 24h)" if ts <= obs_aq else "Forecast (Next 24h)"
                )
            else:
                aqdf["Time Period"] = "Observation / Forecast"
            result["hourly_aq"] = aqdf.reset_index(drop=True)

    except requests.Timeout:
        result["aq_error"] = "Open-Meteo Air Quality API timed out."
    except requests.RequestException as exc:
        result["aq_error"] = f"Unable to reach Air Quality API ({type(exc).__name__})."
    except Exception as exc:
        result["aq_error"] = f"Failed to parse air quality data ({type(exc).__name__})."

    return result


@st.cache_data(ttl=300, max_entries=32, show_spinner=False)
def fetch_regional_comparison(
    selected_location_name: str,
    selected_province: str,
    selected_lat: float,
    selected_lon: float,
    refresh_nonce: int = 0,
) -> tuple[pd.DataFrame, str | None]:
    """Fetch real-time weather & AQI for the active location + benchmark Indonesian cities."""
    _ = refresh_nonce
    by_label = {item["label"]: item for item in INDONESIAN_LOCATIONS}
    targets: list[dict[str, Any]] = [
        {
            "City / Regency": f"{selected_location_name} (Selected)",
            "Province": selected_province,
            "lat": round(float(selected_lat), 4),
            "lon": round(float(selected_lon), 4),
            "is_selected": True,
        }
    ]
    for label in BENCHMARK_COMPARISON_LABELS:
        item = by_label.get(label)
        if not item:
            continue
        if abs(item["lat"] - selected_lat) < 0.05 and abs(item["lon"] - selected_lon) < 0.05:
            continue
        targets.append(
            {
                "City / Regency": item["city_regency"],
                "Province": item["province"],
                "lat": item["lat"],
                "lon": item["lon"],
                "is_selected": False,
            }
        )

    lats = ",".join(str(t["lat"]) for t in targets)
    lons = ",".join(str(t["lon"]) for t in targets)

    try:
        w_resp = requests.get(
            OPEN_METEO_WEATHER_URL,
            params={
                "latitude": lats,
                "longitude": lons,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,weather_code",
                "timezone": "auto",
            },
            headers=HTTP_HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        w_resp.raise_for_status()
        w_payload = w_resp.json()
        w_list = w_payload if isinstance(w_payload, list) else [w_payload]

        aq_list: list[dict[str, Any]] = []
        try:
            aq_resp = requests.get(
                OPEN_METEO_AQ_URL,
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "current": "pm2_5,us_aqi",
                    "timezone": "auto",
                },
                headers=HTTP_HEADERS,
                timeout=REQUEST_TIMEOUT,
            )
            aq_resp.raise_for_status()
            aq_payload = aq_resp.json()
            aq_list = aq_payload if isinstance(aq_payload, list) else [aq_payload]
        except Exception:
            aq_list = [{} for _ in targets]

        rows = []
        for idx, loc in enumerate(targets):
            w_cur = (w_list[idx].get("current") if idx < len(w_list) else {}) or {}
            aq_cur = (aq_list[idx].get("current") if idx < len(aq_list) else {}) or {}
            rows.append(
                {
                    "City / Regency": loc["City / Regency"],
                    "Province": loc["Province"],
                    "Temperature (°C)": w_cur.get("temperature_2m"),
                    "Humidity (%)": w_cur.get("relative_humidity_2m"),
                    "Wind Speed (km/h)": w_cur.get("wind_speed_10m"),
                    "Precipitation (mm)": w_cur.get("precipitation"),
                    "PM2.5 (µg/m³)": aq_cur.get("pm2_5"),
                    "US AQI": aq_cur.get("us_aqi"),
                    "Condition": describe_weather_code(w_cur.get("weather_code")),
                    "Selected": loc["is_selected"],
                }
            )
        return pd.DataFrame(rows), None
    except requests.Timeout:
        return pd.DataFrame(), "Regional comparison timed out while contacting Open-Meteo API."
    except requests.RequestException as exc:
        return pd.DataFrame(), f"Regional comparison is currently unavailable ({type(exc).__name__})."
    except Exception as exc:
        return pd.DataFrame(), f"Failed to parse regional comparison ({type(exc).__name__})."


def compute_timeseries_summary(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Dynamically calculate verified statistical summaries from a real-time DataFrame."""
    rows = []
    for col in numeric_columns:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        rows.append(
            {
                "Metric": col,
                "Valid Records": int(len(vals)),
                "Mean": round(float(vals.mean()), 2),
                "Min": round(float(vals.min()), 2),
                "Max": round(float(vals.max()), 2),
                "Std. Dev.": round(float(vals.std(ddof=1)), 2) if len(vals) > 1 else 0.0,
            }
        )
    return pd.DataFrame(rows)
