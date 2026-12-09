"""Open a catalog destination or a committed, personalized journey."""

from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.components.destination import render_destination
from app.page_bootstrap import render_frame_if_needed
from app.services import catalog_journey, destination_catalog


def render_detail():
    identifier = st.session_state.get("selected_destination")
    if identifier is None:
        st.title("Your next destination")
        st.info(
            "Choose a destination in Discover or find your personal matches in Plan My Journey."
        )
        if st.button("Explore Nepal", key="detail_discover"):
            st.switch_page("pages/discover.py")
        return
    try:
        destination = next(
            (
                row
                for row in destination_catalog()
                if row["destination_id"] == identifier
            ),
            None,
        )
        if destination is None:
            st.info(
                "This destination is no longer in the collection. Explore Nepal to find another place."
            )
            return
        journey = st.session_state.get("active_journey")
        preferences = st.session_state.get("active_preferences", {})
        if journey is None or journey["destination"]["destination_id"] != identifier:
            with st.expander("Make this itinerary yours", expanded=True):
                with st.form(f"destination_plan_{identifier}", border=False):
                    left, right = st.columns(2)
                    days = left.number_input(
                        "Days at this destination",
                        1,
                        90,
                        value=destination["recommended_days"],
                    )
                    style = right.selectbox(
                        "Travel style",
                        [
                            "balanced",
                            "relaxed",
                            "adventure",
                            "trekking",
                            "family",
                            "budget",
                            "luxury",
                        ],
                        format_func=str.title,
                    )
                    update = st.form_submit_button("Build Itinerary", type="primary")
            # Browse plans use catalog duration until the visitor explicitly submits.
            if update:
                journey = catalog_journey(destination, days, style)
                st.session_state["browse_plan"] = journey
            else:
                journey = st.session_state.get("browse_plan")
                if (
                    not journey
                    or journey["destination"]["destination_id"] != identifier
                ):
                    journey = catalog_journey(
                        destination, destination["recommended_days"], "balanced"
                    )
            preferences = {
                "duration": journey["itinerary"]["duration"],
                "travel_style": journey["itinerary"]["travel_style"],
            }
        journey = {**journey, "destination": destination}
        render_destination(journey, preferences)
    except (OSError, ValueError, KeyError, RuntimeError):
        st.error(
            "This itinerary couldn’t be created. Check the number of days and try again."
        )


if not render_frame_if_needed():
    render_detail()
