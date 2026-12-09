"""Explain catalog compatibility using the same evidence as ranking."""

from __future__ import annotations

from typing import Any, Mapping

from src.preprocessing.features import (
    COST_PROXIES_NPR,
    DIFFICULTY_REQUIREMENT,
    FITNESS_CAPACITY,
)
from src.recommendation.ranking import matched_interests


def generate_explanations(
    profile: Mapping[str, Any], destination: Mapping[str, Any]
) -> list[str]:
    """Describe supported preferences; these are not causal model explanations."""
    reasons = []
    for interest, activities in matched_interests(profile, destination).items():
        if interest == destination["category"]:
            reasons.append(f"Matches your {interest.lower()} interest")
        elif interest in activities:
            reasons.append(f"Offers {interest}, one of your requested activities")
        else:
            reasons.append(
                f"Supports your {interest.lower()} interest with {', '.join(activities)}"
            )

    days = int(destination["recommended_days"])
    trip_days = int(profile["trip_duration"])
    if days <= trip_days:
        unit = "day" if days == 1 else "days"
        reasons.append(
            f"Fits your {trip_days}-day trip: the catalog recommends {days} {unit}"
        )
    if COST_PROXIES_NPR[destination["cost_level"]] <= float(profile["budget"]):
        reasons.append(
            f"Fits your budget using the catalog's {destination['cost_level']} cost tier"
        )
    if profile["preferred_season"] in destination["best_season"].split(";"):
        reasons.append(
            f"The catalog lists {profile['preferred_season']} among its best seasons"
        )
    difficulty = destination["difficulty"]
    requirement = DIFFICULTY_REQUIREMENT[difficulty]
    if requirement <= min(
        FITNESS_CAPACITY[profile["fitness_level"]],
        DIFFICULTY_REQUIREMENT[profile["max_difficulty"]],
    ):
        reasons.append(
            f"{difficulty.capitalize()} difficulty fits your {profile['fitness_level']} fitness level and difficulty limit"
        )
    return reasons
