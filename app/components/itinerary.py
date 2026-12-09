"""Present the itinerary generator's real activities as a quiet daily timeline."""

from __future__ import annotations

from html import escape
from typing import Any, Mapping, Sequence

import streamlit as st


def timeline_html(
    days: Sequence[Mapping[str, Any]], *, route_outline: bool = False
) -> str:
    """Format activities without inventing stops, booking times, or trail stages."""
    entries = []
    for day in days:
        activities = day.get("activities", [])
        periods = ("Morning", "Afternoon", "Evening")
        slots = []
        for index, activity in enumerate(activities):
            if route_outline:
                period = "Route plan" if index == 0 else "Optional experience"
            else:
                period = periods[index] if index < len(periods) else "At your pace"
            slots.append(
                f'<div class="itinerary-slot"><span>{period}</span>'
                f"<p>{escape(str(activity))}</p></div>"
            )
        day_number = int(day["day"])
        entries.append(
            f'<section class="timeline-day"><div class="day-number" aria-hidden="true">{day_number:02d}</div>'
            f'<div class="timeline-content"><p class="day-label">DAY {day_number}</p>'
            f'<h4>{escape(str(day["title"]))}</h4>{"".join(slots)}</div></section>'
        )
    return '<div class="timeline">' + "".join(entries) + "</div>"


def render_itinerary(
    plan: Mapping[str, Any],
    *,
    route_destination_id: int | None = None,
    key_prefix: str = "itinerary",
) -> None:
    """Render a generated plan with optional navigation to its destination route."""
    route_outline = plan.get("plan_type") == "route_outline"
    if route_outline:
        st.info(
            "A local guide needs to confirm the daily trail stages, overnight stops, and rest days for this route."
        )
    else:
        st.caption("A suggested daily rhythm. Adjust the order and timing as you go.")
    days = plan.get("days", [])
    st.markdown(
        timeline_html(days[:7], route_outline=route_outline), unsafe_allow_html=True
    )
    if len(days) > 7:
        with st.expander(f"See the remaining {len(days) - 7} days"):
            st.markdown(
                timeline_html(days[7:], route_outline=route_outline),
                unsafe_allow_html=True,
            )
    st.caption(
        "Days are spent at the destination. Allow additional time to travel there and back."
    )
    if route_destination_id is not None and st.button(
        "View Route", key=f"{key_prefix}_route_{route_destination_id}"
    ):
        st.session_state["pending_map_destination"] = route_destination_id
        st.switch_page("pages/maps.py")
