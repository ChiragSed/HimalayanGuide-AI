"""Connect the presentation layer to the existing recommendation and trip APIs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping
from pathlib import Path

import streamlit as st

from src.budget.calculator import calculate_budget
from src.itinerary.generator import generate_itinerary
from src.weather.recommendations import enrich_recommendations
from src.weather.weather_api import weather_for_display

DEFAULT_PREFERENCES = {
    "budget": 20000,
    "duration": 5,
    "travel_style": "adventure",
    "interests": ["Trekking", "Photography"],
    "fitness_level": "moderate",
    "travel_companion": "friends",
    "season": "autumn",
}


@st.cache_resource(show_spinner=False)
def _recommendation_engine(catalog_stamp: tuple, model_stamp: tuple):
    # Loading is deferred until a request is submitted, so the home page works
    # even before the model artifacts have been installed.
    from src.recommendation.recommender import RecommendationEngine

    return RecommendationEngine()


CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "destinations.csv"


def recommendation_engine():
    stamp = CATALOG_PATH.stat()
    model_dir = CATALOG_PATH.parents[1] / "models"
    stamps = tuple(
        (model_dir / name).stat().st_mtime_ns
        for name in ("random_forest.pkl", "encoder.pkl", "model_metadata.json")
    )
    return _recommendation_engine((stamp.st_mtime_ns, stamp.st_size), stamps)


@st.cache_data(show_spinner=False)
def _read_catalog(modified: int, size: int) -> list[dict]:
    from database.database import load_destinations

    return load_destinations(CATALOG_PATH)


def destination_catalog() -> list[dict]:
    """CSV is authoritative; file changes invalidate the presentation cache."""
    stamp = CATALOG_PATH.stat()
    return _read_catalog(stamp.st_mtime_ns, stamp.st_size)


@st.cache_resource(show_spinner=False)
def _synchronize_catalog(modified: int, size: int) -> bool:
    from database.database import initialize_database

    initialize_database()
    return True


def synchronize_catalog() -> None:
    stamp = CATALOG_PATH.stat()
    _synchronize_catalog(stamp.st_mtime_ns, stamp.st_size)


def catalog_journey(
    destination: Mapping,
    duration: int,
    style: str,
    *,
    recommendation=None,
    preferences=None,
) -> dict:
    """Build a real plan for a browsed destination without inventing a match score."""
    request = dict(preferences or {})
    budget = calculate_budget(
        destination,
        duration,
        style,
        include_access_transport=request.get("include_access_transport", True),
    )
    plan = generate_itinerary(destination, duration, style)
    result = dict(
        recommendation
        or {
            "destination": destination["name"],
            "category": destination["category"],
            "reasons": [],
        }
    )
    if "budget" in request:
        result["reasons"] = [
            reason
            for reason in result.get("reasons", [])
            if not reason.startswith("Fits your budget")
        ]
        if budget["total"] <= float(request["budget"]):
            result["reasons"].append("The estimated trip cost fits your budget")
    return {
        "destination": dict(destination),
        "recommendation": result,
        "itinerary": plan,
        "budget": budget,
        "over_budget": max(
            0, budget["total"] - float(request.get("budget", budget["total"]))
        ),
        "has_budget_target": "budget" in request,
    }


def build_journeys(
    preferences: Mapping[str, Any],
    *,
    include_access_transport: bool = True,
    top_k: int = 3,
    prioritize_weather: bool = False,
) -> list[dict[str, Any]]:
    """Return recommendations with independently calculated plans and budgets.

    User requests/results are never globally cached. The model is a shared,
    read-only resource. The itemized estimate can exceed the recommendation
    layer's coarse budget proxy, so affordability is compared explicitly here.
    """
    request = dict(preferences)
    if not request.get("interests"):
        raise ValueError("Choose at least one interest to find your journey.")
    engine = recommendation_engine()
    recommendations = engine.recommend(request, top_k=top_k)
    recommendations = enrich_recommendations(
        recommendations, prioritize_weather=prioritize_weather
    )
    # Presentation metadata follows the current CSV, including newly fetched images.
    catalog = {row["name"]: row for row in destination_catalog()}
    journeys = []
    for recommendation in recommendations:
        destination = catalog[recommendation["destination"]]
        itinerary = generate_itinerary(
            recommendation, request["duration"], request["travel_style"]
        )
        budget = calculate_budget(
            recommendation,
            request["duration"],
            request["travel_style"],
            include_access_transport=include_access_transport,
        )
        difference = budget["total"] - float(request["budget"])
        # A matching cost tier is not proof that the full trip fits the target.
        reasons = [
            reason
            for reason in recommendation["reasons"]
            if not reason.startswith("Fits your budget")
        ]
        if difference <= 0:
            reasons.append("The estimated trip cost fits your budget")
        journeys.append(
            {
                "recommendation": {**recommendation, "reasons": reasons},
                "destination": dict(destination),
                "itinerary": itinerary,
                "budget": budget,
                "over_budget": max(0, difference),
            }
        )
    return journeys


def journey_markdown(journey: Mapping[str, Any]) -> str:
    """Provide a useful download without persisting personal requests on disk."""
    plan, budget = journey["itinerary"], journey["budget"]
    lines = [
        f"# {plan['destination']}",
        "",
        f"{plan['duration']} days · {plan['travel_style'].title()} travel",
        "",
    ]
    for day in plan["days"]:
        lines.extend(
            [
                f"## Day {day['day']} · {day['title']}",
                "",
                *(f"- {activity}" for activity in day["activities"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Estimated budget",
            "",
            "Per Nepali adult; destination days plus the stated transport allowance.",
            "",
        ]
    )
    for category in ("transportation", "accommodation", "food", "activities", "total"):
        lines.append(f"- {category.title()}: NPR {budget[category]:,}")
    lines.extend(
        [
            "",
            "## Planning notes",
            "",
            *(f"- {note}" for note in plan["notes"]),
            "",
            *(f"- {note}" for note in budget["assumptions"]),
            "",
        ]
    )
    if journey["recommendation"].get("weather"):
        weather = weather_for_display(journey["recommendation"]["weather"])
        lines.extend(
            [
                "## Weather at planning time",
                "",
                "Weather data provided by [Open-Meteo](https://open-meteo.com/). This is not a forecast for the full trip.",
                "",
            ]
        )
        if weather["status"] in {"ok", "partial"}:
            for label, key, unit in (
                ("Temperature", "temperature", "°C"),
                ("Humidity", "humidity", "%"),
                ("Rain probability today", "rain_probability", "%"),
            ):
                value = weather.get(key)
                lines.append(
                    f"- {label}: {value:g}{unit}"
                    if value is not None
                    else f"- {label}: unavailable"
                )
            lines.extend(
                [
                    f"- Condition: {weather['condition'] or 'Unavailable'}",
                    f"- Travel suitability: {weather['suitability']['label']}",
                    f"- Observed at: {weather['observed_at']}",
                    f"- Forecast date (Nepal): {weather['forecast_date']}",
                ]
            )
        else:
            lines.append(weather["message"])
    return "\n".join(lines)


def assistant_travel_context(
    destination_name: str | None,
    *,
    journey: Mapping | None = None,
    weather: Mapping | None = None,
) -> dict:
    """Supply application facts without session tokens, credentials, or new requests."""
    if not destination_name:
        return {}
    try:
        destination = next(
            (row for row in destination_catalog() if row["name"] == destination_name),
            None,
        )
    except (OSError, ValueError):
        return {}
    if destination is None:
        return {}
    context = {
        "source": "HimalayanGuide application",
        "destination": {
            key: destination[key]
            for key in (
                "name",
                "description",
                "category",
                "region",
                "activities",
                "difficulty",
                "cost_level",
                "best_season",
                "recommended_days",
            )
            if key in destination
        },
    }
    if journey and journey.get("destination", {}).get("name") == destination_name:
        recommendation = journey.get("recommendation", {})
        context["recommendation"] = {
            key: deepcopy(recommendation[key])
            for key in ("destination", "match_score", "reasons")
            if key in recommendation
        }
        for source, fields in (
            (
                "itinerary",
                ("destination", "duration", "travel_style", "pace", "plan_type", "days", "notes"),
            ),
            (
                "budget",
                (
                    "currency", "basis", "duration", "nights", "accommodation", "food",
                    "activities", "transportation", "total", "estimated_range", "line_items",
                    "assumptions",
                ),
            ),
        ):
            data = journey.get(source, {})
            context[source] = {
                key: deepcopy(data[key]) for key in fields if key in data
            }
        weather = weather or recommendation.get("weather")
    if weather and weather.get("destination") == destination_name:
        current = weather_for_display(weather)
        fields = ("status", "message", "provider")
        if current["status"] in {"ok", "partial"}:
            fields += (
                "temperature", "feels_like", "condition", "humidity", "rain_probability",
                "rain_probability_period", "wind_kph", "forecast_date", "observed_at",
                "suitability",
            )
        context["weather"] = {
            key: deepcopy(current[key]) for key in fields if key in current
        }
    return context


def respond_to_chat(
    message: str, state: dict | None, settings=None, *, travel_context: dict | None = None
):
    """Keep credentials and SDK objects outside Streamlit's session state."""
    from src.chatbot.chatbot import ConversationState, TravelAssistant
    from src.chatbot.gemini_client import GeminiClient

    conversation = ConversationState.model_validate(state or {})
    with GeminiClient(settings) as client:
        return TravelAssistant(client, engine_factory=recommendation_engine).reply(
            message, conversation, travel_context=travel_context
        )


def map_service():
    """Read current SQLite locations; keep route choices in the user's session."""
    from src.maps.map_service import MapService
    from src.maps.map_service import MapDataError

    try:
        synchronize_catalog()
        return MapService()
    except MapDataError:
        raise
    except Exception:
        raise MapDataError(
            "The destination map is temporarily unavailable. Please try again."
        ) from None
