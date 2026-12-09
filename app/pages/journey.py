"""A persistent, anonymous collection of destination plans."""

from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.components.destination import render_destination
from app.journey_state import journey_owner, open_destination, open_route, restore_route
from app.page_bootstrap import render_frame_if_needed
from database.journeys import delete_journey, list_journeys, set_current_journey


def render_journeys():
    st.markdown(
        '<p class="eyebrow">THE PLACES YOU’RE LOOKING FORWARD TO</p><h1>My Journey</h1><p class="section-subtitle">Your saved places, plans, and a little room for possibility.</p>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Bookmark this page to return to your saved journeys. Keep the link private: anyone with it can access this collection. No account required."
    )
    owner = journey_owner()
    try:
        saved = list_journeys(owner)
    except Exception:
        st.error("Your saved journeys couldn’t be opened right now. Please try again.")
        return
    if not saved:
        st.subheader("Your next chapter starts here.")
        st.write(
            "Save a destination to keep its itinerary, budget, weather, and route together."
        )
        if st.button("Plan My Journey", key="empty_journey_plan", type="primary"):
            st.switch_page("pages/plan.py")
        return
    for record in saved:
        identifier = record["journey_id"]
        journey = record["journey"]
        with st.container(key=f"saved_{identifier}"):
            st.subheader(record["title"])
            score = journey["recommendation"].get("match_score")
            st.caption(
                (f"{score:.0f}% Preference Match · " if score is not None else "")
                + f"NPR {journey['budget']['total']:,} estimated"
                + (" · Current trip" if record["is_current"] else "")
            )
            view, route, current, remove = st.columns(4)
            if view.button("View Itinerary", key=f"saved_view_{identifier}"):
                st.session_state["active_saved_id"] = identifier
                st.session_state["opening_saved_journey"] = True
                open_destination(
                    record["destination_id"], journey, record["preferences"]
                )
            if route.button("View Route", key=f"saved_route_{identifier}"):
                st.session_state["active_saved_id"] = identifier
                if journey.get("route_preferences"):
                    restore_route(journey["route_preferences"])
                open_route(record["destination_id"])
            try:
                if current.button(
                    "Make current trip",
                    key=f"saved_current_{identifier}",
                    disabled=record["is_current"],
                ):
                    set_current_journey(owner, identifier)
                    st.rerun()
                if remove.button("Remove", key=f"saved_remove_{identifier}"):
                    delete_journey(owner, identifier)
                    if st.session_state.get("active_saved_id") == identifier:
                        st.session_state.pop("active_saved_id", None)
                    st.rerun()
            except Exception:
                st.error("This saved journey couldn’t be updated. Please try again.")
    current = next((record for record in saved if record["is_current"]), None)
    if current:
        st.session_state["active_saved_id"] = current["journey_id"]
        if current["journey"].get("route_preferences"):
            restore_route(current["journey"]["route_preferences"])
        st.divider()
        st.subheader("Your current trip")
        try:
            render_destination(
                current["journey"],
                current["preferences"],
                key_prefix="current",
                allow_save=False,
            )
        except (ValueError, KeyError, OSError):
            st.info(
                "Part of this saved plan is unavailable. Open the destination to rebuild it."
            )


if not render_frame_if_needed():
    render_journeys()
