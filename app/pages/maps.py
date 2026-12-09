"""Explore database destinations and arrange an ordered sightseeing route."""

from hashlib import sha256
from html import escape
import json
from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st
from streamlit_folium import st_folium

from app.page_bootstrap import render_frame_if_needed
from app.components.route import render_route_metrics
from app.services import map_service
from src.maps.map_service import MAX_ROUTE_STOPS, MapDataError


def _route_editor(service, destination, radius):
    nearby = service.nearby_attractions(destination, radius_km=radius, limit=60)
    by_id = {row["destination_id"]: row for row in nearby}
    context = (destination["destination_id"], radius)
    saved = st.session_state.get("map_preferences", {})
    if (
        st.session_state.get("map_route_context") != context
        or "map_stop_ids" not in st.session_state
    ):
        restore = saved.get("context") == context
        st.session_state["map_stop_ids"] = (
            saved["stops"]
            if restore
            else service.suggested_stops(destination, radius_km=radius)
        )
        st.session_state["map_use_stay"] = (
            saved.get("use_stay", False) if restore else False
        )
        st.session_state["map_stay_lat"] = saved.get("latitude") if restore else None
        st.session_state["map_stay_lon"] = saved.get("longitude") if restore else None
        st.session_state["map_stay_name"] = (
            saved.get("name", "My stay") if restore else "My stay"
        )
        st.session_state["map_route_context"] = context
    st.session_state["map_stop_ids"] = [
        identifier
        for identifier in st.session_state.get("map_stop_ids", [])
        if identifier in by_id
    ]
    with st.expander("Make this route yours"):
        if nearby:
            stops = st.multiselect(
                "Attractions, in visiting order",
                list(by_id),
                key="map_stop_ids",
                max_selections=MAX_ROUTE_STOPS,
                format_func=lambda identifier: by_id[identifier]["name"],
                help="Stops follow the order you select them. Remove and re-add a stop to move it later.",
            )
        else:
            stops = []
            st.info(
                "There are no other catalog destinations in this radius. Try a wider search area."
            )
        st.caption(
            "Nearby places are measured straight-line from your destination. Check their difficulty and visit length before adding them."
        )
        use_stay = st.checkbox("Start from my hotel or stay", key="map_use_stay")
        start = None
        if use_stay:
            name = st.text_input(
                "Name of your stay", value="My stay", max_chars=100, key="map_stay_name"
            )
            left, right = st.columns(2)
            latitude = left.number_input(
                "Stay latitude",
                min_value=26.0,
                max_value=31.0,
                value=None,
                format="%.5f",
                key="map_stay_lat",
            )
            longitude = right.number_input(
                "Stay longitude",
                min_value=80.0,
                max_value=89.0,
                value=None,
                format="%.5f",
                key="map_stay_lon",
            )
            st.caption(
                "Enter the coordinates of your actual stay. This starting point is kept only in this session."
            )
            start = {"name": name, "latitude": latitude, "longitude": longitude}
    # Streamlit removes widget keys when navigating away. Keep a separate copy
    # so an unfinished route survives a visit to Discover, Weather, or Home.
    st.session_state["map_preferences"] = {
        "context": context,
        "destination_id": destination["destination_id"],
        "radius": radius,
        "stops": list(stops),
        "use_stay": use_stay,
        "name": st.session_state.get("map_stay_name", "My stay"),
        "latitude": st.session_state.get("map_stay_lat"),
        "longitude": st.session_state.get("map_stay_lon"),
    }
    return stops, start


def _render_route(plan):
    with st.container(key="map_route_summary"):
        st.markdown(
            '<p class="eyebrow">ROUTE PLAN</p><h3>Your travel route</h3>',
            unsafe_allow_html=True,
        )
        entries = []
        for index, point in enumerate(plan["points"], 1):
            role = (
                "Your stay · coordinates supplied by you"
                if point["role"] == "start"
                else "Starting destination" if index == 1 else "Attraction"
            )
            entries.append(
                f'<li><span class="route-number">{index}</span><div><strong>{escape(point["name"])}</strong>'
                f"<small>{role}<br>{point['latitude']:.5f}, {point['longitude']:.5f}</small></div></li>"
            )
        st.markdown(
            '<ol class="map-route-list">' + "".join(entries) + "</ol>",
            unsafe_allow_html=True,
        )
        render_route_metrics(plan)


def render_maps() -> None:
    with st.container(key="maps_heading"):
        st.markdown(
            '<p class="eyebrow">SEE WHERE THE DAY TAKES YOU</p><h1>A little closer to everywhere.</h1>'
            '<p class="section-subtitle">Find your destination, explore nearby places, and put your stops in order.</p>',
            unsafe_allow_html=True,
        )
    try:
        service = map_service()
    except MapDataError as error:
        st.error(str(error))
        return
    catalog = {row["destination_id"]: row for row in service.destinations}
    pending = st.session_state.pop("pending_map_destination", None)
    default_id = next(
        (
            identifier
            for identifier, row in catalog.items()
            if row["name"] == "Pokhara Lakeside"
        ),
        next(iter(catalog)),
    )
    if pending in catalog:
        st.session_state["map_destination"] = pending
    elif st.session_state.get("map_destination") not in catalog:
        selected = st.session_state.get("map_preferences", {}).get(
            "destination_id", st.session_state.get("selected_destination")
        )
        st.session_state["map_destination"] = (
            selected if selected in catalog else default_id
        )
    if "map_radius" not in st.session_state:
        st.session_state["map_radius"] = st.session_state.get(
            "map_preferences", {}
        ).get("radius", 25)
    destination_column, radius_column = st.columns([3, 1], gap="large")
    with destination_column:
        destination_id = st.selectbox(
            "Explore a destination",
            list(catalog),
            key="map_destination",
            format_func=lambda identifier: catalog[identifier]["name"],
        )
    with radius_column:
        radius = st.select_slider(
            "Nearby search radius",
            options=[5, 10, 25, 50, 100],
            value=25,
            format_func=lambda value: f"{value} km",
            key="map_radius",
        )
    destination = catalog[destination_id]
    stops, start = _route_editor(service, destination, radius)
    refresh = st.button("Refresh route", key="refresh_road_route")
    try:
        plan = service.plan_route(
            destination_id, stop_ids=stops, start=start, radius_km=radius, refresh=refresh
        )
    except ValueError as error:
        st.info(str(error))
        return
    st.markdown(
        f'<div class="map-destination-info"><p class="eyebrow">{escape(destination["region"])} · {escape(destination["category"])}</p>'
        f"<h2>{escape(destination['name'])}</h2><p>{escape(destination['description'])}</p></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"{destination['latitude']:.5f}, {destination['longitude']:.5f} · {destination['difficulty'].title()} difficulty · "
        f"Suggested stay: {destination['recommended_days']} days · Best seasons: {destination['best_season'].replace(';', ', ')}"
    )
    map_column, route_column = st.columns([1.9, 1], gap="large")
    with map_column:
        map_key = sha256(
            json.dumps(
                [plan["points"], plan["route"], destination_id, radius], sort_keys=True
            ).encode()
        ).hexdigest()[:16]
        with st.container(key="interactive_map"):
            st_folium(
                service.create_map(plan),
                key=f"journey_map_{map_key}",
                height=520,
                use_container_width=True,
                returned_objects=[],
            )
        st.caption(
            "Numbered green markers follow your route. Sand-colored dots are other nearby catalog places. Click a marker for its coordinates."
        )
        st.markdown(
            "[© OpenStreetMap contributors](https://www.openstreetmap.org/copyright) · "
            "[Report a map issue](https://www.openstreetmap.org/fixthemap)"
        )
    with route_column:
        _render_route(plan)
        if st.session_state.get("active_saved_id"):
            if st.button(
                "Save route to my journey", key="save_map_route", type="primary"
            ):
                try:
                    from app.journey_state import journey_owner
                    from database.journeys import get_journey, save_journey

                    owner = journey_owner()
                    saved = get_journey(owner, st.session_state["active_saved_id"])
                    if not saved or saved["destination_id"] != destination_id:
                        st.info(
                            "Open the route from the matching saved journey to update it."
                        )
                    else:
                        saved["journey"]["route_preferences"] = st.session_state[
                            "map_preferences"
                        ]
                        save_journey(
                            owner,
                            saved["journey"],
                            saved["preferences"],
                            journey_id=saved["journey_id"],
                            make_current=saved["is_current"],
                        )
                        st.success("Your route choices are saved with this journey.")
                except Exception:
                    st.error(
                        "Your route couldn’t be saved right now. Your current choices remain here."
                    )
    with st.expander(
        f"Nearby places · {len(plan['nearby_attractions'])} in this search area"
    ):
        if not plan["nearby_attractions"]:
            st.write("No nearby catalog attractions found. Try expanding the radius.")
        for row in plan["nearby_attractions"]:
            st.write(
                f"**{row['name']}** · {row['distance_km']:.1f} km straight-line · {row['difficulty']} · {row['recommended_days']} days"
            )
            st.caption(row["description"])


if not render_frame_if_needed():
    render_maps()
