"""Pure scoring functions; all component scores use the interval [0, 1]."""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Mapping, Sequence

from src.preprocessing.features import INTEREST_ACTIVITIES

# Each activity maps to one existing training category. Exact activity requests
# remain separate in the recommendation profile, so photography does not imply
# that the user explicitly requested every Nature activity.
ACTIVITY_CATEGORIES = {
    activity: category
    for category, activities in {
        "Trekking": ("trekking", "hiking", "short hike", "camping"),
        "Adventure": ("rafting", "bungee jumping", "river camping", "bridge walk"),
        "Wildlife": ("guided safari", "birdwatching"),
        "Culture": (
            "heritage walk",
            "architecture",
            "museum visit",
            "craft shopping",
            "food tasting",
            "pottery",
            "homestay",
        ),
        "Religious": ("pilgrimage", "monastery visit", "cave visit"),
        "Nature": (
            "photography",
            "lake walk",
            "lake viewing",
            "forest walk",
            "nature walk",
            "garden walk",
            "mountain viewing",
            "viewpoint visit",
            "sunrise viewing",
            "waterfall viewing",
        ),
        "Family": ("boating", "picnic", "cable car", "tea garden walk"),
        "Luxury": ("resort stay",),
    }.items()
    for activity in activities
}

DESTINATION_MATCH_FEATURES = (
    "budget_match",
    "duration_match",
    "fitness_match",
    "season_match",
    "difficulty_match",
)


def _unit_score(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number between 0 and 1")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return result


def matched_interests(
    profile: Mapping[str, Any],
    destination: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Return evidence for requested interests supported by this destination.

    A category matches the primary category or a listed activity in Phase 2's
    category/activity dictionary. An explicit activity requires that exact tag.
    The values contain matched activity tags (possibly empty for category-only
    matches). Ranking and explanations share this evidence.
    """
    activities = set(destination["activities"].split(";"))
    matches = {}
    for interest in profile["requested_interests"]:
        if interest in INTEREST_ACTIVITIES:
            evidence = sorted(activities & INTEREST_ACTIVITIES[interest])
            if destination["category"] == interest or evidence:
                matches[interest] = evidence
        elif interest in activities:
            matches[interest] = [interest]
    return matches


def preference_compatibility(
    profile: Mapping[str, Any], destination: Mapping[str, Any]
) -> float:
    """Fraction of distinct requested category/activity interests supported."""
    requested = set(profile["requested_interests"])
    if not requested:
        raise ValueError("At least one requested interest is required")
    return len(matched_interests(profile, destination)) / len(requested)


def destination_matching_score(features: Mapping[str, float]) -> float:
    """Mean shared budget, duration, fitness, season, and pace/difficulty fit.

    Hard filtering makes the first four equal to one for eligible candidates.
    Pace remains a soft preference, using the same rule as model training.
    """
    return sum(
        _unit_score(features[name], name) for name in DESTINATION_MATCH_FEATURES
    ) / len(DESTINATION_MATCH_FEATURES)


def calculate_final_score(
    ml_score: float, compatibility: float, destination_match: float
) -> float:
    """Combine positive compatibility scores with the requested 60/20/20 weights."""
    return (
        0.6 * _unit_score(ml_score, "ml_score")
        + 0.2 * _unit_score(compatibility, "preference_compatibility")
        + 0.2 * _unit_score(destination_match, "destination_match")
    )


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return int(top_k)


def rank_destinations(
    predictions: Sequence[Mapping[str, Any]], top_k: int = 5
) -> list[dict[str, Any]]:
    """Return copies sorted by unrounded score, then ML score, then stable ID."""
    limit = validate_top_k(top_k)
    ranked = []
    for prediction in predictions:
        row = dict(prediction)
        row["final_score"] = calculate_final_score(
            row["ml_score"],
            row["preference_compatibility"],
            row["destination_match"],
        )
        ranked.append(row)
    ranked.sort(
        key=lambda row: (-row["final_score"], -row["ml_score"], row["destination_id"])
    )
    return ranked[:limit]
