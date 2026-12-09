"""Deterministic matching features shared by offline and future online code.

These are fixed project heuristics, not learned parameters or quoted costs.
Inputs must be normalized with preprocess_surveys() and load_destinations().
No rating, preferred destination, identifier, or population statistic is used.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

FEATURE_VERSION = "1.0"
FEATURE_COLUMNS = (
    "budget_match",
    "duration_match",
    "interest_similarity",
    "fitness_match",
    "season_match",
    "activity_match",
    "difficulty_match",
)

# Relative whole-experience tiers from Phase 1 mapped to provisional NPR proxies.
# These require calibration against collected survey data in later phases.
COST_PROXIES_NPR = {"low": 5000.0, "medium": 20000.0, "high": 60000.0}
FITNESS_CAPACITY = {"low": 1, "moderate": 2, "high": 3}
DIFFICULTY_REQUIREMENT = {"easy": 1, "moderate": 2, "challenging": 3}
PACE_MATCH = {
    "relaxed": {"easy": 1.0, "moderate": 0.5, "challenging": 0.0},
    "balanced": {"easy": 1.0, "moderate": 1.0, "challenging": 0.5},
    "active": {"easy": 0.5, "moderate": 1.0, "challenging": 1.0},
}
INTEREST_ACTIVITIES = {
    "Trekking": {
        "trekking",
        "hiking",
        "short hike",
        "mountain viewing",
        "forest walk",
        "camping",
    },
    "Adventure": {
        "trekking",
        "hiking",
        "rafting",
        "bungee jumping",
        "river camping",
        "bridge walk",
    },
    "Wildlife": {"guided safari", "birdwatching", "nature walk", "photography"},
    "Culture": {
        "heritage walk",
        "architecture",
        "museum visit",
        "craft shopping",
        "food tasting",
        "pottery",
        "homestay",
    },
    "Religious": {
        "pilgrimage",
        "monastery visit",
        "heritage walk",
        "architecture",
        "cave visit",
    },
    "Nature": {
        "lake walk",
        "lake viewing",
        "forest walk",
        "nature walk",
        "garden walk",
        "birdwatching",
        "photography",
        "mountain viewing",
        "viewpoint visit",
        "sunrise viewing",
        "waterfall viewing",
    },
    "Family": {
        "boating",
        "lake walk",
        "garden walk",
        "picnic",
        "cable car",
        "tea garden walk",
        "food tasting",
        "short hike",
    },
    "Luxury": {
        "resort stay",
        "food tasting",
        "lake walk",
        "viewpoint visit",
        "sunrise viewing",
    },
}


def engineer_features(
    profile: Mapping[str, Any], destination: Mapping[str, Any]
) -> dict[str, float]:
    """Return the seven model inputs in a fixed order, each in [0, 1].

    Interest similarity is cosine similarity between the user's multi-hot
    category vector and the destination's one-hot primary category vector.
    Activity match captures secondary interests beyond that primary category.
    """
    interests = set(profile["interests"].split(";"))
    activities = set(destination["activities"].split(";"))
    if (
        not interests <= INTEREST_ACTIVITIES.keys()
        or not activities
        or "" in activities
    ):
        raise ValueError(
            "Feature inputs must contain normalized interests and activities"
        )
    desired_activities = set().union(
        *(INTEREST_ACTIVITIES[interest] for interest in interests)
    )
    budget, duration, days = (
        float(profile["budget"]),
        float(profile["trip_duration"]),
        float(destination["recommended_days"]),
    )
    if (
        not all(math.isfinite(value) for value in (budget, duration, days))
        or budget < 0
        or duration < 1
        or days < 1
    ):
        raise ValueError("Budget and durations must be finite normalized values")
    features = {
        "budget_match": min(1.0, budget / COST_PROXIES_NPR[destination["cost_level"]]),
        "duration_match": min(1.0, duration / days),
        "interest_similarity": (
            1.0 / math.sqrt(len(interests))
            if destination["category"] in interests
            else 0.0
        ),
        "fitness_match": min(
            1.0,
            FITNESS_CAPACITY[profile["fitness_level"]]
            / DIFFICULTY_REQUIREMENT[destination["difficulty"]],
        ),
        "season_match": float(
            profile["preferred_season"] in destination["best_season"].split(";")
        ),
        "activity_match": len(activities & desired_activities) / len(activities),
        "difficulty_match": PACE_MATCH[profile["travel_style"]][
            destination["difficulty"]
        ],
    }
    if any(
        not math.isfinite(value) or not 0 <= value <= 1 for value in features.values()
    ):
        raise ValueError(
            "Feature inputs must produce finite values between zero and one"
        )
    return features
