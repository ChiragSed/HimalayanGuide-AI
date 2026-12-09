"""Shared route measurements and honest access notices for the existing maps."""

import streamlit as st

from src.maps.providers import ROAD_ROUTING_UNAVAILABLE


def travel_time_text(minutes: float) -> str:
    hours, remainder = divmod(round(minutes), 60)
    if hours:
        return f"{hours} hr {remainder} min" if remainder else f"{hours} hr"
    return f"{remainder} min"


def render_route_metrics(plan: dict) -> None:
    route = plan["route"]
    if route["kind"] in {"road", "walking"}:
        label = "Driving distance" if route["kind"] == "road" else "Walking distance"
        st.caption(f"{label}: {route['distance_km']:.1f} km")
        st.caption(
            f"Estimated travel time: {travel_time_text(route['duration_minutes'])}"
        )
        st.caption(f"Route source: {route['source']}")
        st.caption(
            "The route connects matched access points. Reaching some markers may require walking."
        )
    else:
        notice = plan.get("routing_notice")
        if notice or len(plan["points"]) > 1:
            st.info(notice or ROAD_ROUTING_UNAVAILABLE)
        if plan.get("routing_detail"):
            st.caption(plan["routing_detail"])
        if len(plan["points"]) > 1:
            st.caption(
                f"Straight-line distance between stops: {plan['straight_line_total_km']:.1f} km."
            )
        else:
            st.caption("Choose nearby attractions to add more stops to your route.")
        st.caption(
            "Dashed lines show destination order only. Road and trail access need local confirmation."
        )
    if plan.get("trekking_notice"):
        st.info(plan["trekking_notice"])
