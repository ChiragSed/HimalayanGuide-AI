"""A session-scoped Gemini travel conversation in the existing travel UI."""

import logging
from pathlib import Path
import sys

# Direct page requests must resolve the app package before importing helpers.
project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.services import assistant_travel_context, respond_to_chat
from app.services import catalog_journey, destination_catalog, recommendation_engine
from app.components.cards import render_catalog_card
from app.journey_state import open_destination, open_route
from app.page_bootstrap import render_frame_if_needed

LOGGER = logging.getLogger(__name__)
EXAMPLES = {
    "Where should I go for 4 days?": "Where should I go for 4 days?",
    "I have NPR 30,000 and want adventure.": "I have NPR 30000 and want adventure.",
    "Plan a family trip.": "Plan a family trip.",
    "What should I see in Pokhara?": "What should I see in Pokhara?",
}


def _recommended_places(state):
    """Link only the structured destinations returned by the existing ML system."""
    if not state.get("recommendations"):
        return
    try:
        catalog = {row["name"]: row for row in destination_catalog()}
    except (OSError, ValueError):
        st.info("Destination details are temporarily unavailable.")
        return
    st.subheader("Places to picture yourself")
    preferences = {
        key: value
        for key, value in state.get("preferences", {}).items()
        if value is not None
    }
    for column, recommendation in zip(st.columns(3), state["recommendations"][:3]):
        row = catalog.get(recommendation["destination"])
        if not row:
            continue
        with column:
            st.caption(f"{recommendation['match_score']:.0f}% Preference Match")
            explore = render_catalog_card(row, key_prefix="assistant")
            build = st.button(
                "Build Itinerary",
                key=f"assistant_build_{row['destination_id']}",
                width="stretch",
            )
            if explore or build:
                try:
                    request = dict(preferences)
                    if isinstance(request.get("budget"), str):
                        request["budget"] = recommendation_engine().process_user_input(
                            request
                        )["budget"]
                    journey = catalog_journey(
                        row,
                        request.get("duration", row["recommended_days"]),
                        request.get("travel_style", "balanced"),
                        recommendation=recommendation,
                        preferences=request,
                    )
                    open_destination(row["destination_id"], journey, request)
                except (ValueError, OSError, KeyError, RuntimeError):
                    st.error(
                        "This itinerary couldn’t be loaded. Please try Plan My Journey."
                    )
            if st.button(
                "View Route",
                key=f"assistant_route_{row['destination_id']}",
                width="stretch",
            ):
                open_route(row["destination_id"])


def render_chatbot() -> None:
    with st.container(key="assistant_heading"):
        st.markdown(
            '<p class="eyebrow">HIMALAYANGUIDE ASSISTANT</p><h1>How can I help plan your journey?</h1><p class="section-subtitle">A few ideas, a little conversation, and a journey that fits you.</p>',
            unsafe_allow_html=True,
        )

    # Home and Discover stay usable if the optional API dependencies are absent.
    try:
        from config.settings import GeminiSettings
        from src.chatbot.gemini_client import AssistantError, UNAVAILABLE_MESSAGE

        settings = GeminiSettings.load()
    except ImportError:
        st.info("Install requirements.txt to enable the travel assistant.")
        return
    except (OSError, ValueError):
        st.error(
            "The assistant settings couldn't be loaded. Check the project's .env configuration."
        )
        return

    if not settings.configured:
        st.info(
            "AI Travel Assistant is not configured yet. "
            "Add GEMINI_API_KEY to your .env file to enable the travel assistant."
        )
    st.caption(
        "Messages, travel preferences, and selected destination context are sent to Gemini to generate replies. Match scores come from the recommendation engine."
    )

    state = st.session_state.get("assistant_state", {})
    context = st.session_state.get("assistant_destination")
    if context:
        st.caption(f"Planning around {context}")
        if st.button("Clear destination context", key="clear_assistant_context"):
            st.session_state.pop("assistant_destination", None)
            st.session_state.pop("assistant_context_preferences", None)
            st.session_state.pop("assistant_context_journey", None)
            st.rerun()
    if not state and st.session_state.get("assistant_context_preferences"):
        from src.chatbot.intent_parser import TravelPreferences

        allowed = TravelPreferences.model_fields
        data = {
            key: value
            for key, value in st.session_state["assistant_context_preferences"].items()
            if key in allowed
        }
        try:
            state = {
                "preferences": TravelPreferences.model_validate(data).model_dump(
                    mode="json"
                )
            }
        except ValueError:
            state = {}
    messages = state.get("messages", [])
    prompt = None
    with st.container(key="assistant_conversation"):
        if messages or st.session_state.get("assistant_pending"):
            if st.button("New conversation", key="reset_assistant"):
                for key in ("assistant_state", "assistant_pending", "assistant_error"):
                    st.session_state.pop(key, None)
                st.rerun()
        if not messages and not st.session_state.get("assistant_pending"):
            st.markdown(
                '<div class="assistant-welcome"><h3>What does your kind of Nepal look like?</h3><p>Tell me your budget, how long you have, and what you love doing. <br>We can work out the rest together.</p></div>',
                unsafe_allow_html=True,
            )
            for label, example in EXAMPLES.items():
                if st.button(
                    label + "  ↗",
                    key=f"chat_example_{label}",
                    disabled=not settings.configured,
                    width="stretch",
                ):
                    prompt = example
        for index, message in enumerate(messages):
            with st.chat_message(message["role"]):
                with st.container(key=f"{message['role']}_message_{index}"):
                    st.markdown(message["content"])
        if st.session_state.get("assistant_pending"):
            with st.chat_message("user"):
                with st.container(key="user_message_pending"):
                    st.markdown(st.session_state["assistant_pending"])
            st.error(
                UNAVAILABLE_MESSAGE
                if st.session_state.get("assistant_provider") != "Gemini"
                else st.session_state.get("assistant_error", UNAVAILABLE_MESSAGE)
            )
            retry, dismiss = st.columns([1, 3])
            with retry:
                if st.button(
                    "Try again", key="retry_assistant", disabled=not settings.configured
                ):
                    prompt = st.session_state["assistant_pending"]
            with dismiss:
                if st.button("Dismiss", key="dismiss_assistant"):
                    st.session_state.pop("assistant_pending", None)
                    st.session_state.pop("assistant_error", None)
                    st.rerun()

    submitted = st.chat_input(
        "Tell me about your trip…",
        key="travel_chat_input",
        disabled=not settings.configured,
        max_chars=4000,
    )
    prompt = submitted or prompt
    _recommended_places(state)
    if prompt:
        if context and context.casefold() not in prompt.casefold():
            prompt = f"I’m considering {context}. {prompt}"
        try:
            with st.spinner("Thinking through your journey…"):
                journey = (
                    st.session_state.get("assistant_context_journey")
                    or st.session_state.get("active_journey")
                    or {}
                )
                identifier = journey.get("destination", {}).get("destination_id")
                travel_context = assistant_travel_context(
                    context,
                    journey=journey,
                    weather=st.session_state.get(f"detail_weather_{identifier}"),
                )
                result = respond_to_chat(
                    prompt, state, settings, travel_context=travel_context
                )
            st.session_state["assistant_state"] = result.state.model_dump(mode="json")
            st.session_state["assistant_provider"] = "Gemini"
            st.session_state.pop("assistant_pending", None)
            st.session_state.pop("assistant_error", None)
        except (AssistantError, ValueError) as error:
            st.session_state["assistant_pending"] = prompt
            st.session_state["assistant_provider"] = "Gemini"
            # Only the client adapter's sanitized messages reach the UI.
            st.session_state["assistant_error"] = (
                str(error)
                if isinstance(error, AssistantError)
                else "This message couldn't be processed. Please rephrase it and try again."
            )
        except Exception as error:
            LOGGER.error("Travel assistant failed (%s)", type(error).__name__)
            st.session_state["assistant_pending"] = prompt
            st.session_state["assistant_provider"] = "Gemini"
            st.session_state["assistant_error"] = UNAVAILABLE_MESSAGE
        st.rerun()


if not render_frame_if_needed():
    render_chatbot()
