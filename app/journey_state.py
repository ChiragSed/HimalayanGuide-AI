"""Session selections and a private, bookmarkable anonymous journey collection."""

from __future__ import annotations

from uuid import UUID, uuid4
from copy import deepcopy

import streamlit as st


def journey_owner() -> str:
    """A random capability link survives reloads without sharing all visitors' trips.

    The URL token is deliberately not an account. Anyone with this private link
    can open its saved journeys; the My Journey page explains this explicitly.
    """
    owner = st.session_state.get("journey_owner")
    if owner is None:
        candidate = st.query_params.get("journeys", "")
        try:
            owner = (
                str(UUID(candidate)) if UUID(candidate).version == 4 else str(uuid4())
            )
        except (ValueError, TypeError, AttributeError):
            owner = str(uuid4())
        st.session_state["journey_owner"] = owner
    if st.query_params.get("journeys") != owner:
        st.query_params["journeys"] = owner
    return owner


def open_destination(
    destination_id: int, journey: dict | None = None, preferences: dict | None = None
) -> None:
    if not st.session_state.pop("opening_saved_journey", False):
        st.session_state.pop("active_saved_id", None)
    st.session_state["selected_destination"] = destination_id
    st.session_state["active_journey"] = journey
    st.session_state["active_preferences"] = dict(preferences or {})
    if journey and journey.get("route_preferences"):
        restore_route(journey["route_preferences"])
    st.switch_page("pages/destination.py")


def open_route(destination_id: int) -> None:
    st.session_state["pending_map_destination"] = destination_id
    st.switch_page("pages/maps.py")


def restore_route(preferences: dict) -> None:
    """Restore JSON route choices before map widgets are instantiated."""
    restored = deepcopy(preferences)
    restored["context"] = tuple(restored["context"])
    st.session_state["map_preferences"] = restored
    st.session_state["map_radius"] = restored["radius"]
    st.session_state.pop("map_route_context", None)
