"""A seven-step planner connected to the trained recommendation engine."""

from copy import deepcopy
from pathlib import Path
import sys

project_root = str(Path(__file__).resolve().parents[2])
if sys.path[0] != project_root:
    sys.path.insert(0, project_root)

import streamlit as st

from app.components.cards import render_destination_card
from app.journey_state import open_destination
from app.page_bootstrap import render_frame_if_needed
from app.planning import (
    ACTIVITY_OPTIONS,
    BUDGET_OPTIONS,
    DEFAULT_DRAFT,
    DURATION_OPTIONS,
    INTEREST_OPTIONS,
    MONTHS,
    STYLE_OPTIONS,
    planner_preferences,
)
import app.services as services

QUESTIONS = [
    "What’s your travel style?",
    "How long do you have?",
    "What’s your budget?",
    "Who are you traveling with?",
    "What are you interested in?",
    "How active do you want your trip to be?",
    "When are you traveling?",
]


def _options(label, options, value, key):
    return st.radio(
        label, list(options), index=list(options).index(value), horizontal=True, key=key
    )


def _go_to_step(step):
    st.session_state["planner_step"] = step
    st.session_state.pop("planning_error", None)


def _submit_plan():
    draft = st.session_state["planner_draft"]
    for field, widget in {
        "season": "plan_season",
        "month": "plan_month",
        "timing": "plan_timing",
        "prioritize_weather": "pref_prioritize_weather",
    }.items():
        if widget in st.session_state:
            draft[field] = st.session_state[widget]
    st.session_state.pop("journeys", None)
    st.session_state.pop("planning_error", None)
    try:
        request = planner_preferences(draft)
        with st.spinner("Finding places for your kind of journey…"):
            journeys = services.build_journeys(
                request,
                top_k=5,
                include_access_transport=draft["include_access_transport"],
                prioritize_weather=draft["prioritize_weather"],
            )
        st.session_state["submitted_preferences"] = {
            **request,
            "include_access_transport": draft["include_access_transport"],
            "prioritize_weather": draft["prioritize_weather"],
        }
        st.session_state["journeys"] = journeys
        st.session_state["planner_step"] = 7
    except ValueError:
        st.session_state["planning_error"] = (
            "We couldn’t plan this combination. Please check your preferences and try again."
        )
    except Exception:
        st.session_state["planning_error"] = (
            "Your journey couldn’t be loaded right now. Please try again in a moment."
        )


def render_plan() -> None:
    if "planner_draft" not in st.session_state:
        st.session_state["planner_draft"] = deepcopy(DEFAULT_DRAFT)
    draft = st.session_state["planner_draft"]
    preset = st.session_state.pop("planner_style", None)
    if preset in STYLE_OPTIONS:
        draft["style"] = preset
        st.session_state["planner_step"] = 0
        st.session_state.pop("journeys", None)
    step = st.session_state.get("planner_step", 0)
    st.markdown(
        '<p class="eyebrow">A FEW DETAILS. A WORLD OF POSSIBILITIES.</p><h1>Plan My Journey</h1><p class="section-subtitle">Tell us how you travel. We’ll help you find where to go.</p>',
        unsafe_allow_html=True,
    )
    if step < 7:
        st.progress((step + 1) / 7, text=f"Step {step + 1} of 7")
        with st.container(key="guided_planner"):
            st.subheader(QUESTIONS[step])
            if step == 0:
                draft["style"] = _options(
                    "Your kind of journey", STYLE_OPTIONS, draft["style"], "plan_style"
                )
            elif step == 1:
                band = _options(
                    "Time to explore",
                    DURATION_OPTIONS,
                    draft["duration_band"],
                    "plan_duration_band",
                )
                if band != draft["duration_band"]:
                    draft["duration"] = DURATION_OPTIONS[band]
                    st.session_state["plan_duration"] = draft["duration"]
                draft["duration_band"] = band
                draft["duration"] = st.number_input(
                    "Days at your destination",
                    1,
                    90,
                    value=int(draft["duration"]),
                    key="plan_duration",
                )
                st.caption(
                    "You can fine-tune the number of days. Allow additional time for travel there and back."
                )
            elif step == 2:
                band = _options(
                    "Your budget range",
                    BUDGET_OPTIONS,
                    draft["budget_band"],
                    "plan_budget_band",
                )
                if band != draft["budget_band"]:
                    draft["budget"] = BUDGET_OPTIONS[band]
                    st.session_state["plan_budget"] = draft["budget"]
                draft["budget_band"] = band
                draft["budget"] = st.number_input(
                    "Budget per person · NPR",
                    1000,
                    1000000,
                    value=int(draft["budget"]),
                    step=1000,
                    key="plan_budget",
                )
                draft["include_access_transport"] = st.checkbox(
                    "Include return travel from Kathmandu",
                    value=draft["include_access_transport"],
                    key="plan_access",
                )
                st.caption(
                    "Estimates use Nepali adult rates and one private room per traveler. International flights are excluded."
                )
            elif step == 3:
                draft["companion"] = _options(
                    "Your travel companions",
                    ["Solo", "Friends", "Family", "Couple", "Group"],
                    draft["companion"],
                    "plan_companion",
                )
            elif step == 4:
                draft["interests"] = st.multiselect(
                    "The things you love",
                    INTEREST_OPTIONS,
                    default=draft["interests"],
                    key="plan_interests",
                )
                st.caption(
                    "Choose at least one. A mix of interests helps make the journey yours."
                )
            elif step == 5:
                draft["activity"] = _options(
                    "Your preferred pace",
                    ACTIVITY_OPTIONS,
                    draft["activity"],
                    "plan_activity",
                )
                st.caption(
                    "Choose a level that feels comfortable. Relaxed and easy trips exclude demanding trails."
                )
            else:
                draft["timing"] = _options(
                    "Plan by", ["Season", "Month"], draft["timing"], "plan_timing"
                )
                if draft["timing"] == "Month":
                    draft["month"] = st.selectbox(
                        "Travel month",
                        MONTHS,
                        index=MONTHS.index(draft["month"]),
                        key="plan_month",
                    )
                else:
                    draft["season"] = _options(
                        "Travel season",
                        ["spring", "summer", "autumn", "winter"],
                        draft["season"],
                        "plan_season",
                    )
                draft["prioritize_weather"] = st.checkbox(
                    "Prioritize today’s weather",
                    value=draft["prioritize_weather"],
                    key="pref_prioritize_weather",
                    help="For trips happening now. Today’s conditions do not forecast a future month.",
                )
            back, forward = st.columns([1, 2])
            back.button(
                "Back",
                key="planner_back",
                disabled=step == 0,
                on_click=_go_to_step,
                args=(step - 1,),
            )
            if step < 6:
                forward.button(
                    "Continue →",
                    key="planner_continue",
                    type="primary",
                    disabled=step == 4 and not draft["interests"],
                    on_click=_go_to_step,
                    args=(step + 1,),
                )
            else:
                forward.button(
                    "Find My Journey →",
                    key="find_journey",
                    type="primary",
                    on_click=_submit_plan,
                )
    if st.session_state.get("planning_error"):
        st.error(st.session_state["planning_error"])
    if step == 7:
        _results()


def _results():
    journeys = st.session_state.get("journeys", [])
    preferences = st.session_state.get("submitted_preferences", {})
    st.markdown("<h2>Your Nepal Journey</h2>", unsafe_allow_html=True)
    st.caption(
        f"{preferences.get('duration', '')} days · {str(preferences.get('season', '')).title()} · Up to five places matched to your preferences"
    )
    st.button(
        "Refine my preferences", key="refine_plan", on_click=_go_to_step, args=(0,)
    )
    if not journeys:
        st.info(
            "No destinations match all these preferences yet. Try a different season, more days, or a larger budget. Keep fitness at a level that feels comfortable."
        )
        return
    st.caption(
        "Preference Match helps compare places. It is not a guarantee of enjoyment. Budget estimates may exceed your target."
    )
    for offset in range(0, len(journeys), 3):
        for column, journey in zip(
            st.columns(3, gap="large"), journeys[offset : offset + 3]
        ):
            with column:
                if render_destination_card(journey, selected=False):
                    open_destination(
                        journey["destination"]["destination_id"], journey, preferences
                    )


if not render_frame_if_needed():
    render_plan()
