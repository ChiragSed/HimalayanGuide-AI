"""HimalayanGuide AI: a connected Nepal travel experience."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.cards import render_catalog_card
from app.components.navbar import render_footer, render_navbar
from app.components.styles import apply_styles
from app.journey_state import journey_owner, open_destination
from app.page_bootstrap import FRAME_KEY
from app.services import destination_catalog


def render_home() -> None:
    with st.container(key="home_hero"):
        st.markdown(
            '<div class="hero-copy"><p class="hero-eyebrow">HIMALAYANGUIDE AI</p><h1>Discover Nepal,<br>your way.</h1><p class="hero-description">Personalized journeys shaped around your interests, <br>time, budget and the way you travel.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Plan My Journey →", type="primary", key="start_planning"):
            st.switch_page("pages/plan.py")
        if st.button("Explore Nepal", key="explore_nepal"):
            st.switch_page("pages/discover.py")
        st.markdown(
            '<div class="hero-location"><span class="location-dot"></span> The Annapurna Himalayas, Nepal</div>',
            unsafe_allow_html=True,
        )
    with st.container(key="home_intro"):
        st.markdown(
            '<p class="eyebrow">FROM THE VALLEYS TO THE HIGH HIMALAYA</p><h2>Explore Nepal</h2><p class="section-subtitle">Find a place that stays with you.</p>',
            unsafe_allow_html=True,
        )
    try:
        catalog = destination_catalog()
        # Editorial selection uses catalog names only; all photo paths are data-driven.
        names = [
            "Pokhara Lakeside",
            "Upper Mustang",
            "Chitwan National Park",
            "Everest Base Camp",
            "Lumbini",
            "Kathmandu Durbar Square",
        ]
        indexed = {row["name"]: row for row in catalog}
        featured = [indexed[name] for name in names if name in indexed]
        for offset in range(0, len(featured), 3):
            for column, row in zip(
                st.columns(3, gap="large"), featured[offset : offset + 3]
            ):
                with column:
                    if render_catalog_card(row, key_prefix="home"):
                        open_destination(row["destination_id"])
    except (OSError, ValueError):
        st.info(
            "The destination collection is temporarily unavailable. You can still explore the guide."
        )
    with st.container(key="home_styles"):
        st.markdown(
            '<p class="eyebrow">FOLLOW WHAT MOVES YOU</p><h2>Travel your way</h2>',
            unsafe_allow_html=True,
        )
        styles = [
            ("Adventure", "Adventure"),
            ("Nature", "Nature"),
            ("Culture", "Culture"),
            ("Wildlife", "Wildlife"),
            ("Spiritual", "Religious"),
            ("Family", "Family"),
        ]
        for column, (label, category) in zip(st.columns(6), styles):
            if column.button(label, key=f"style_{category}", width="stretch"):
                st.session_state["browse_category"] = category
                st.switch_page("pages/discover.py")
    with st.container(key="home_note"):
        st.markdown(
            '<p class="eyebrow">PLAN AROUND YOU</p><h2>A journey with your name on it.</h2><p>Tell us how you travel. We’ll help you find where to go.</p>',
            unsafe_allow_html=True,
        )
        if st.button("Let’s plan your journey", key="home_plan_bottom", type="primary"):
            st.switch_page("pages/plan.py")


st.set_page_config(
    page_title="HimalayanGuide AI · Discover Nepal",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_styles()
journey_owner()
home_page = st.Page(render_home, title="Home", default=True)
discover_page = st.Page("pages/discover.py", title="Discover", url_path="discover")
plan_page = st.Page("pages/plan.py", title="Plan My Journey", url_path="plan")
chatbot_page = st.Page(
    "pages/assistant.py", title="HimalayanGuide Assistant", url_path="assistant"
)
weather_page = st.Page("pages/weather.py", title="Weather", url_path="weather")
maps_page = st.Page("pages/maps.py", title="Route Planner", url_path="maps")
journey_page = st.Page("pages/journey.py", title="My Journey", url_path="journey")
destination_page = st.Page(
    "pages/destination.py", title="Destination", url_path="destination"
)
page = st.navigation(
    [
        home_page,
        discover_page,
        plan_page,
        chatbot_page,
        weather_page,
        maps_page,
        journey_page,
        destination_page,
    ],
    position="hidden",
)
render_navbar(
    home_page,
    discover_page,
    chatbot_page,
    weather_page,
    maps_page,
    plan_page=plan_page,
    journey_page=journey_page,
)
st.session_state[FRAME_KEY] = True
try:
    page.run()
finally:
    st.session_state.pop(FRAME_KEY, None)
render_footer()
