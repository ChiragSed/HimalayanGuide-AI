"""Photographic discovery of the authoritative Nepal destination catalog."""

from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.components.cards import render_catalog_card
from app.journey_state import open_destination
from app.page_bootstrap import render_frame_if_needed
from app.planning import filter_destinations
from app.services import destination_catalog


def render_discover() -> None:
    st.markdown(
        '<p class="eyebrow">A COUNTRY OF POSSIBILITIES</p><h1>Find your corner of Nepal.</h1><p class="section-subtitle">Lakeside mornings, mountain trails, and places with a story to tell.</p>',
        unsafe_allow_html=True,
    )
    try:
        catalog = destination_catalog()
    except (OSError, ValueError):
        st.error(
            "The destination collection is temporarily unavailable. Please try again."
        )
        return
    pending = st.session_state.pop("browse_category", None)
    categories = ["All", *sorted({row["category"] for row in catalog})]
    if pending in categories:
        st.session_state["browse_filter_category"] = pending
    search = st.text_input(
        "Search Nepal",
        placeholder="A destination, landscape, or experience…",
        key="browse_search",
    )
    with st.expander("Find your kind of place", expanded=True):
        first = st.columns(3)
        category = first[0].selectbox(
            "Category", categories, key="browse_filter_category"
        )
        region = first[1].selectbox(
            "Region",
            ["All", *sorted({row["region"] for row in catalog})],
            key="browse_region",
        )
        budget = first[2].selectbox(
            "Budget level",
            ["All", "low", "medium", "high"],
            format_func=str.title,
            key="browse_budget",
        )
        second = st.columns(3)
        difficulty = second[0].selectbox(
            "Difficulty",
            ["All", "easy", "moderate", "challenging"],
            format_func=str.title,
            key="browse_difficulty",
        )
        season = second[1].selectbox(
            "Season",
            ["All", "spring", "summer", "autumn", "winter"],
            format_func=str.title,
            key="browse_season",
        )
        duration = second[2].select_slider(
            "Time available",
            options=[1, 2, 3, 5, 7, 14, 21, 30, 90],
            value=90,
            format_func=lambda days: (
                "Any duration" if days == 90 else f"Up to {days} days"
            ),
            key="browse_duration",
        )
    destinations = filter_destinations(
        catalog,
        category=category,
        region=region,
        budget=budget,
        difficulty=difficulty,
        season=season,
        duration=duration,
        search=search,
    )
    st.caption(
        f"{len(destinations)} places to explore · Find your personal matches in Plan My Journey"
    )
    if not destinations:
        st.info(
            "No places match these filters. Try another season or a little more time."
        )
        return
    pages = (len(destinations) + 11) // 12
    page = (
        st.selectbox(
            "Collection page", list(range(1, pages + 1)), key=f"browse_page_{pages}"
        )
        if pages > 1
        else 1
    )
    visible = destinations[(page - 1) * 12 : page * 12]
    for offset in range(0, len(visible), 3):
        for column, row in zip(
            st.columns(3, gap="large"), visible[offset : offset + 3]
        ):
            with column:
                if render_catalog_card(row, key_prefix="browse"):
                    open_destination(row["destination_id"])


if not render_frame_if_needed():
    render_discover()
