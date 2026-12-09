"""Minimal, native Streamlit navigation that preserves the user's session."""

from __future__ import annotations

from html import escape

import streamlit as st

from app.components.images import photo_credits

LOGO = '<svg width="34" height="34" viewBox="0 0 36 36" aria-hidden="true" fill="none" xmlns="http://www.w3.org/2000/svg"><rect width="36" height="36" rx="11" fill="#244e42"/><path d="m6 26 10-16 7 12 3-5 5 9H6Z" stroke="white" stroke-width="1.6" stroke-linejoin="round"/><path d="m12 16 4 3 3-3" stroke="white" stroke-width="1.4"/></svg>'


def render_navbar(
    home_page,
    discover_page,
    chatbot_page,
    weather_page,
    maps_page=None,
    *,
    plan_page=None,
    journey_page=None,
) -> None:
    """Use native page links so navigation keeps the current travel session."""
    destinations = [(home_page, "Home"), (discover_page, "Discover")]
    if plan_page is not None:
        destinations.append((plan_page, "Plan My Journey"))
    destinations.extend([(chatbot_page, "Assistant"), (weather_page, "Weather")])
    if journey_page is not None:
        destinations.append((journey_page, "My Journey"))
    elif maps_page is not None:
        destinations.append((maps_page, "Maps"))
    with st.container(key="navigation"):
        brand, *links = st.columns(
            [3.15, *[1.5 if len(label) > 10 else 1.1 for _, label in destinations]],
            vertical_alignment="center",
            gap="small",
        )
        with brand:
            st.markdown(
                f'<div class="brand">{LOGO}<span>HimalayanGuide <span class="brand-ai">AI</span></span></div>',
                unsafe_allow_html=True,
            )
        for column, (page, label) in zip(links, destinations):
            with column:
                st.page_link(page, label=label, width="stretch")


def render_footer() -> None:
    with st.container(key="footer"):
        left, right = st.columns([4, 1], vertical_alignment="center")
        with left:
            st.markdown(
                '<div class="footer-wordmark">HimalayanGuide AI <span>A little closer to Nepal.</span></div>',
                unsafe_allow_html=True,
            )
        with right:
            with st.popover("About this guide", width="stretch"):
                st.markdown("**Made for a more personal journey.**")
                st.caption(
                    "Match scores compare your travel preferences; prices are planning estimates. "
                    "The recommendation model was trained on demonstration survey data."
                )
                st.markdown("**Photography**")
                st.caption(
                    "Real photographs from Wikimedia Commons. Each destination includes its photo source and license."
                )
                hero_photo = photo_credits().get("annapurna")
                for photo in [hero_photo] if hero_photo else []:
                    source = escape(photo.get("source", ""), quote=True)
                    license_url = escape(photo.get("license_url", ""), quote=True)
                    credit = escape(photo.get("artist", ""))
                    if source.startswith("https://"):
                        credit = f'<a href="{source}" target="_blank" rel="noopener noreferrer">{credit}</a>'
                    license_text = escape(photo.get("license", ""))
                    if license_url.startswith("https://"):
                        license_text = f'<a href="{license_url}" target="_blank" rel="noopener noreferrer">{license_text}</a>'
                    st.markdown(
                        f'<p class="photo-credit">Hero and fallback: {escape(photo.get("alt", "Nepal mountains"))}<br>{credit} · {license_text}. Display cropped to fit.</p>',
                        unsafe_allow_html=True,
                    )
