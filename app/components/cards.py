"""Travel cards and a readable itinerary/budget detail view."""

from __future__ import annotations

from html import escape
from typing import Any, Mapping

import streamlit as st

from app.components.images import destination_photo
from app.components.itinerary import render_itinerary
from app.services import journey_markdown
from app.components.weather import render_weather_report, weather_summary_html


def _photo_html(destination: Mapping[str, Any], badge: str = "") -> str:
    photo = destination_photo(destination)
    caption = (
        f'<span class="inspiration-caption">{escape(photo["caption"])}</span>'
        if photo["caption"]
        else ""
    )
    badge_html = f'<span class="match-pill">{escape(badge)}</span>' if badge else ""
    return (
        f'<div class="destination-image"><img src="{photo["uri"]}" '
        f'alt="{escape(photo["alt"], quote=True)}" loading="lazy" decoding="async">'
        f"{badge_html}{caption}</div>"
    )


def render_catalog_card(
    destination: Mapping[str, Any],
    *,
    key_prefix: str = "browse",
    button_label: str = "Explore Destination",
) -> bool:
    """A catalog preview, using the row's image and descriptive travel details."""
    identifier = destination["destination_id"]
    days = int(destination["recommended_days"])
    duration = f"{days} {'day' if days == 1 else 'days'}"
    with st.container(key=f"{key_prefix}_card_{identifier}"):
        st.markdown(
            f'<article class="destination-card catalog-card">{_photo_html(destination)}'
            f'<p class="destination-meta">{escape(str(destination["region"]))} <span>·</span> {escape(str(destination["category"]))}</p>'
            f'<h3>{escape(str(destination["name"]))}</h3>'
            f'<p class="catalog-description">{escape(str(destination.get("description", "")))}</p>'
            f'<p class="catalog-facts">{duration} <span>·</span> {escape(str(destination["difficulty"]).capitalize())} pace</p></article>',
            unsafe_allow_html=True,
        )
        return st.button(
            button_label,
            key=f"{key_prefix}_explore_{identifier}",
            width="stretch",
        )


def render_destination_card(
    journey: Mapping[str, Any], *, selected: bool = False, key_prefix: str = ""
) -> bool:
    recommendation, destination, plan = (
        journey["recommendation"],
        journey["destination"],
        journey["itinerary"],
    )
    reasons = recommendation.get("reasons", [])
    suggested_days = plan["recommended_duration"]
    concise_reasons = [
        *reasons[:2],
        f"Suggested stay: {suggested_days} {'day' if suggested_days == 1 else 'days'}",
    ]
    reason_html = "".join(
        f'<li><span aria-hidden="true">✓</span>{escape(reason)}</li>'
        for reason in concise_reasons
    )
    target_note = (
        '<span class="over-budget-text">Above your target</span>'
        if journey["over_budget"]
        else "<span>Within your target</span>"
    )
    with st.container(key=f"{key_prefix}destination_{destination['destination_id']}"):
        st.markdown(
            f"""<article class="destination-card {"is-selected" if selected else ""}">
            {_photo_html(destination, f'{recommendation["match_score"]:.0f}% Preference Match')}
            <p class="destination-meta">{escape(destination["region"])} <span>·</span> {escape(destination["category"])}</p>
            <h3>{escape(destination["name"])}</h3><ul class="reason-list">{reason_html}</ul>
            {weather_summary_html(recommendation.get("weather"))}
            <div class="card-estimate"><strong>NPR {journey["budget"]["total"]:,}<small> / person</small></strong>{target_note}</div>
            </article>""",
            unsafe_allow_html=True,
        )
        return st.button(
            "Explore Destination",
            key=f"{key_prefix}view_{destination['destination_id']}",
            type="primary" if selected else "secondary",
            width="stretch",
        )


def render_journey_detail(journey: Mapping[str, Any]) -> None:
    plan, budget, destination = (
        journey["itinerary"],
        journey["budget"],
        journey["destination"],
    )
    with st.container(key="journey_detail"):
        st.markdown(
            f'<p class="eyebrow">A LITTLE PLANNING. MORE EXPLORING.</p><h2>Your days in {escape(plan["destination"])}</h2>'
            f'<p class="section-subtitle">{plan["duration"]} days · {escape(plan["pace"].title())} pace · Room to make it yours</p>',
            unsafe_allow_html=True,
        )
        if st.button(
            "Explore this journey on the map",
            key=f"map_journey_{destination['destination_id']}",
        ):
            st.session_state["pending_map_destination"] = destination["destination_id"]
            st.switch_page("pages/maps.py")
        if journey["recommendation"].get("weather"):
            with st.expander("Weather for this destination today"):
                render_weather_report(
                    journey["recommendation"]["weather"], compact=True
                )
        itinerary_column, budget_column = st.columns([1.65, 1], gap="large")
        with itinerary_column:
            render_itinerary(plan)
            with st.expander("Why this journey fits"):
                for reason in journey["recommendation"]["reasons"]:
                    # Plain st.write avoids interpolating catalog text into HTML.
                    st.write(f"✓ {reason}")
            with st.expander("Planning notes"):
                for note in plan["notes"]:
                    st.write(note)
        with budget_column:
            with st.container(key="budget_summary"):
                st.markdown(
                    f'<p class="eyebrow">YOUR TRIP, ESTIMATED</p><div class="budget-total"><span>NPR</span> {budget["total"]:,}</div>'
                    f'<p class="budget-basis">Per Nepali adult · {budget["nights"]} nights</p>',
                    unsafe_allow_html=True,
                )
                rows = "".join(
                    f'<div class="budget-row"><span>{label}</span><strong>NPR {budget[key]:,}</strong></div>'
                    for key, label in (
                        ("transportation", "Transportation"),
                        ("accommodation", "Accommodation"),
                        ("food", "Food & drinks"),
                        ("activities", "Activities"),
                    )
                )
                st.markdown(
                    f'<div class="budget-breakdown">{rows}</div><p class="budget-range">Allow around NPR {budget["estimated_range"]["low"]:,}–{budget["estimated_range"]["high"]:,}</p>',
                    unsafe_allow_html=True,
                )
                if journey["over_budget"]:
                    st.markdown(
                        f'<p class="budget-note">This estimate is NPR {journey["over_budget"]:,.0f} above your target.</p>',
                        unsafe_allow_html=True,
                    )
                elif journey.get("has_budget_target", True):
                    st.markdown(
                        '<p class="budget-fit">✓ Within your estimated budget</p>',
                        unsafe_allow_html=True,
                    )
                st.download_button(
                    "Download this journey",
                    journey_markdown(journey),
                    file_name=f"nepal-journey-{destination['destination_id']}.md",
                    mime="text/markdown",
                    type="primary",
                    width="stretch",
                    key=f"download_{destination['destination_id']}",
                )
                st.caption(
                    "Estimates are indicative and may vary depending on travel style, season and actual prices."
                )
            with st.expander("What the estimate includes"):
                for note in budget["assumptions"]:
                    st.write(note)
                st.caption(
                    f"Rates reviewed {budget['rates_reviewed_on']}. The range is an allowance for planning, not a price guarantee."
                )
