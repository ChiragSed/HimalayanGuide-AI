"""Current destination weather, with explicit checks and refresh controls."""

from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.components.weather import render_weather_report
from app.page_bootstrap import render_frame_if_needed
from src.weather.weather_api import destination_catalog, get_weather


def render_weather() -> None:
    with st.container(key="weather_heading"):
        st.markdown(
            '<p class="eyebrow">A LITTLE LOOK AHEAD</p><h1>Make the most of today.</h1>'
            '<p class="section-subtitle">Current skies, today’s rain forecast, and a little help with your outdoor plans.</p>',
            unsafe_allow_html=True,
        )
    try:
        names = sorted(place["name"] for place in destination_catalog())
        if not names:
            raise ValueError
    except (OSError, ValueError):
        st.info(
            "Weather data is temporarily unavailable. The destination collection could not be loaded."
        )
        return
    with st.form("weather_search", border=False):
        st.selectbox(
            "Where are you heading?",
            names,
            index=names.index("Pokhara Lakeside") if "Pokhara Lakeside" in names else 0,
            key="weather_destination",
        )
        check = st.form_submit_button("Check weather", type="primary")
    if check:
        with st.spinner("Checking the skies…"):
            st.session_state["weather_result"] = get_weather(
                st.session_state["weather_destination"]
            )
    result = st.session_state.get("weather_result")
    if result:
        if st.button("Refresh now", key="refresh_weather"):
            with st.spinner("Refreshing current conditions…"):
                result = get_weather(result["destination"], refresh=True)
                st.session_state["weather_result"] = result
        if result["status"] not in {"ok", "partial"}:
            st.subheader(result["destination"])
        render_weather_report(result)
    else:
        with st.container(key="weather_empty"):
            st.markdown(
                '<div class="weather-sun" aria-hidden="true">☀</div><h3>Every day has its own kind of adventure.</h3>'
                "<p>Choose a destination to see the latest conditions.<br>We’ll help you find a good day to get outside.</p>",
                unsafe_allow_html=True,
            )
        st.caption(
            "Today’s conditions are separate from your trip’s seasonal preferences."
        )
        st.markdown("Weather data provided by [Open-Meteo](https://open-meteo.com/).")


if not render_frame_if_needed():
    render_weather()
