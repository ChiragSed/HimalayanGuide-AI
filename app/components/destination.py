"""One destination view connects existing travel services and saved journeys."""

from copy import deepcopy
from html import escape
import json

import streamlit as st
from streamlit_folium import st_folium

from app.components.cards import render_journey_detail
from app.components.images import destination_photo
from app.components.weather import render_weather_report
from app.components.route import render_route_metrics
from app.journey_state import journey_owner, open_route
from app.services import map_service, recommendation_engine, synchronize_catalog
from database.journeys import save_journey
from src.preprocessing.features import engineer_features
from src.recommendation.ranking import preference_compatibility
from src.weather.weather_api import get_weather


def fit_indicators(journey, preferences):
    """Describe evidence with the same normalized preferences used for ranking."""
    allowed = {
        "budget",
        "duration",
        "travel_style",
        "interests",
        "fitness_level",
        "travel_companion",
        "season",
        "max_difficulty",
    }
    request = {key: value for key, value in preferences.items() if key in allowed}
    profile = recommendation_engine().process_user_input(request)
    row = journey["destination"]
    features = engineer_features(profile, row)
    interest = preference_compatibility(profile, row)
    return [
        ("Budget", "Above target" if journey["over_budget"] else "Fits your target"),
        (
            "Interests",
            (
                "Excellent"
                if interest >= 0.8
                else "Good" if interest >= 0.4 else "Some overlap"
            ),
        ),
        ("Duration", "Good" if features["duration_match"] == 1 else "Needs more time"),
        (
            "Season",
            "Excellent" if features["season_match"] == 1 else "Outside best season",
        ),
        ("Fitness", "Good" if features["fitness_match"] == 1 else "More demanding"),
    ]


def _photo_credit(photo):
    with st.expander("Photo source & license"):
        if photo.get("attribution"):
            st.write(photo["attribution"])
        if photo.get("source"):
            st.caption(photo["source"])
        if photo.get("source_url", "").startswith("https://"):
            st.link_button("Original photograph", photo["source_url"])
        if photo.get("license"):
            st.caption(f"License: {photo['license']}")
        if photo.get("license_url", "").startswith(("https://", "http://")):
            st.link_button("License terms", photo["license_url"])
        st.caption("Photographs may be resized and cropped for display.")


def render_destination(
    journey: dict, preferences: dict, *, key_prefix="detail", allow_save=True
):
    destination = journey["destination"]
    identifier = destination["destination_id"]
    recommendation = journey["recommendation"]
    photo = destination_photo(destination)
    st.markdown(
        f'<p class="eyebrow">{escape(destination["region"])} · {escape(destination["category"])}</p><h1>{escape(destination["name"])}</h1><p class="section-subtitle">{escape(destination["description"])}</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<figure class="destination-hero"><img src="{photo["uri"]}" alt="{escape(photo["alt"], quote=True)}"><figcaption>{escape(photo["caption"])}</figcaption></figure>',
        unsafe_allow_html=True,
    )
    score = recommendation.get("match_score")
    stay = destination["recommended_days"]
    stay_label = f"{stay} {'day' if stay == 1 else 'days'}"
    if score is not None:
        st.markdown(
            f'<p class="detail-match">{score:.0f}% <span>Preference Match</span></p>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="destination-facts"><span>Suggested stay<strong>{stay_label}</strong></span><span>Difficulty<strong>{escape(destination["difficulty"].title())}</strong></span><span>Estimated trip cost<strong>NPR {journey["budget"]["total"]:,}</strong></span><span>Best seasons<strong>{escape(destination["best_season"].replace(";", " · ").title())}</strong></span></div>',
        unsafe_allow_html=True,
    )
    save, route, assistant = st.columns(3)
    if allow_save and save.button(
        "Save to My Journey", type="primary", key=f"{key_prefix}_save"
    ):
        try:
            synchronize_catalog()
            snapshot = deepcopy(journey)
            route_preferences = st.session_state.get("map_preferences", {})
            if route_preferences.get("destination_id") == identifier:
                snapshot["route_preferences"] = json.loads(
                    json.dumps(route_preferences)
                )
            record = save_journey(
                journey_owner(),
                snapshot,
                preferences,
                journey_id=st.session_state.get("active_saved_id"),
            )
            st.session_state["active_saved_id"] = record["journey_id"]
            st.success("Saved. Your itinerary and estimate are ready in My Journey.")
        except Exception:
            st.error(
                "We couldn’t save this journey right now. Your plan is still available here."
            )
    if route.button("View Route", key=f"{key_prefix}_route"):
        open_route(identifier)
    if assistant.button("Ask HimalayanGuide Assistant", key=f"{key_prefix}_assistant"):
        st.session_state["assistant_destination"] = destination["name"]
        st.session_state["assistant_context_preferences"] = preferences
        st.session_state["assistant_context_journey"] = deepcopy(journey)
        st.switch_page("pages/assistant.py")
    if score is not None:
        st.subheader("Why we picked this")
        try:
            indicators = fit_indicators(journey, preferences)
            st.markdown(
                '<div class="fit-indicators">'
                + "".join(
                    f"<div><span>{escape(label)}</span><strong>{escape(value)}</strong></div>"
                    for label, value in indicators
                )
                + "</div>",
                unsafe_allow_html=True,
            )
        except (OSError, ValueError, RuntimeError, KeyError):
            pass  # The original model-grounded reasons remain available.
        for reason in recommendation.get("reasons", []):
            st.write(f"✓ {reason}")
    else:
        st.caption(
            "Exploring the collection? Plan My Journey will find your personal preference matches."
        )
    st.subheader("A look at today’s weather")
    weather_key = f"detail_weather_{identifier}"
    if weather_key not in st.session_state:
        st.session_state[weather_key] = recommendation.get("weather") or get_weather(
            identifier
        )
    if st.button("Refresh weather", key=f"{key_prefix}_refresh_weather"):
        st.session_state[weather_key] = get_weather(identifier, refresh=True)
    reading = st.session_state[weather_key]
    if reading.get("status") not in {"ok", "partial"}:
        st.info("Weather information is temporarily unavailable.")
    else:
        render_weather_report(reading, compact=True)
    st.caption(
        "Current conditions describe today, not the full trip or a future travel month."
    )
    render_journey_detail(journey)
    st.subheader("See your journey on the map")
    try:
        service = map_service()
        saved_route = journey.get("route_preferences")
        if saved_route and saved_route.get("destination_id") == identifier:
            start = (
                {
                    "name": saved_route["name"],
                    "latitude": saved_route["latitude"],
                    "longitude": saved_route["longitude"],
                }
                if saved_route.get("use_stay")
                else None
            )
            plan = service.plan_route(
                identifier,
                stop_ids=saved_route["stops"],
                radius_km=saved_route["radius"],
                start=start,
            )
        else:
            plan = service.plan_route(identifier)
        from hashlib import sha256

        route_stamp = sha256(
            json.dumps(plan["route"], sort_keys=True).encode()
        ).hexdigest()[:12]
        st_folium(
            service.create_map(plan),
            key=f"{key_prefix}_map_{identifier}_{route_stamp}",
            height=410,
            use_container_width=True,
            returned_objects=[],
        )
        render_route_metrics(plan)
    except Exception:
        st.info(
            "The map is temporarily unavailable. Your itinerary and budget are still available."
        )
    _photo_credit(photo)
