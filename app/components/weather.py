"""Shared weather presentation for the Weather page and destination journeys."""

from datetime import datetime
from html import escape

import streamlit as st

from src.weather.weather_api import NEPAL_TIME, weather_for_display


def weather_summary_html(weather: dict | None) -> str:
    if not weather:
        return ""
    current = weather_for_display(weather)
    if current["status"] not in {"ok", "partial"}:
        text = (
            "Weather needs a refresh"
            if current["status"] == "stale"
            else "Live weather unavailable"
        )
        return f'<div class="weather-strip weather-unknown"><span>TODAY’S WEATHER</span><p>{text}</p></div>'
    temperature = current.get("temperature")
    degrees = f"{temperature:g}°C · " if temperature is not None else ""
    label = current["suitability"]["label"]
    message = {
        "Excellent": "Excellent conditions for travel",
        "Good": "Good conditions for travel",
        "Fair": "Mixed conditions for outdoor plans",
        "Poor": "Poor conditions for outdoor plans",
        "Unknown": "Travel suitability unavailable",
    }[label]
    return (
        f'<div class="weather-strip"><span>TODAY’S WEATHER</span><p>{escape(degrees + (current["condition"] or "Condition unavailable"))}</p>'
        f"<small>{escape(message)}</small></div>"
    )


def _measurement(value, suffix):
    return f"{value:g}{suffix}" if value is not None else "Unavailable"


def render_weather_report(weather: dict, *, compact: bool = False) -> None:
    current = weather_for_display(weather)
    if current["status"] not in {"ok", "partial"}:
        st.info(current["message"])
        st.markdown("Weather data provided by [Open-Meteo](https://open-meteo.com/).")
        return
    rating = current["suitability"]
    temperature = _measurement(current.get("temperature"), "°C")
    values = [
        ("Humidity", _measurement(current.get("humidity"), "%")),
        ("Rain chance today", _measurement(current.get("rain_probability"), "%")),
        ("Wind now", _measurement(current.get("wind_kph"), " km/h")),
    ]
    metrics = "".join(
        f"<div><span>{label}</span><strong>{value}</strong></div>"
        for label, value in values
    )
    tone = (
        "favorable"
        if rating["label"] in {"Excellent", "Good"}
        else "caution" if rating["label"] in {"Fair", "Poor"} else "unknown"
    )
    st.markdown(
        f"""<section class="weather-report {"weather-compact" if compact else ""}">
        <p class="eyebrow">TODAY AT {escape(current["destination"].upper())}</p>
        <div class="weather-temperature">{temperature}</div><p class="weather-condition">{escape(current.get("condition") or "Condition unavailable")}</p>
        <p>Feels like {_measurement(current.get("feels_like"), "°C")}</p>
        <div class="weather-metrics">{metrics}</div>
        <div class="weather-suitability"><span class="suitability-badge {tone}">{rating["label"]}</span><span>Travel suitability today</span></div>
        </section>""",
        unsafe_allow_html=True,
    )
    with st.expander("Why this recommendation?"):
        for reason in rating["reasons"]:
            st.write(f"• {reason}")
        st.caption(
            "A general sightseeing estimate for today. Use the seasonal guidance when planning a future trip."
        )
    with st.expander("Weather details"):
        observed = datetime.fromisoformat(current["observed_at"]).astimezone(NEPAL_TIME)
        st.caption(
            f"Observed {observed:%d %b, %H:%M} Nepal time · Rain chance is for {current['forecast_date'] or 'today (unavailable)'}. "
            f"{'Cached reading' if current.get('is_cached') else 'Latest check'}; readings expire after at most 10 minutes."
        )
        if current.get("forecast_condition"):
            st.caption(
                f"Today's forecast: {current['forecast_condition']}. "
                f"Maximum wind: {_measurement(current.get('forecast_maxwind_kph'), ' km/h')}."
            )
        st.caption(
            f"Precipitation now: {_measurement(current.get('precipitation_mm'), ' mm')}. "
            "Rain chance today is the highest forecast probability during the day."
        )
        st.caption("Conditions can differ along trails and at higher elevations.")
    st.markdown("Weather data provided by [Open-Meteo](https://open-meteo.com/).")
