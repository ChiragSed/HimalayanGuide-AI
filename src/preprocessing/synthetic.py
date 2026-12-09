"""Reproducible demonstration surveys; never presented as collected responses."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from database.database import CATEGORIES, SEASON_ORDER
from src.preprocessing.features import FEATURE_COLUMNS, engineer_features
from src.preprocessing.preprocess import SURVEY_COLUMNS


def generate_synthetic_survey(
    destinations: list[dict[str, Any]],
    *,
    users: int = 120,
    ratings_per_user: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate sparse ratings, with preferences and all randomness from one seed.

    Ratings partly depend on our own features. Evaluation on them measures how
    well a model reproduces this simulator, not real recommendation quality.
    """
    if type(users) is not int or not 1 <= users <= 10000:
        raise ValueError("users must be an integer between 1 and 10000")
    if type(ratings_per_user) is not int or not 1 <= ratings_per_user <= len(
        destinations
    ):
        raise ValueError("ratings_per_user must be between 1 and the destination count")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    catalog = sorted(
        destinations, key=lambda destination: destination["destination_id"]
    )
    destination_effects = rng.normal(0, 0.2, len(catalog))
    weights = np.array([0.16, 0.12, 0.24, 0.12, 0.12, 0.14, 0.10])
    rows = []
    for index in range(users):
        profile = {
            "user_id": f"SYN-{index + 1:04d}",
            "age": int(rng.integers(18, 71)),
            "budget": int(
                rng.choice(
                    [5000, 10000, 15000, 20000, 30000, 45000, 60000, 90000, 120000]
                )
            ),
            "trip_duration": int(rng.choice([2, 3, 5, 7, 10, 14, 18, 21])),
            "travel_style": str(rng.choice(["relaxed", "balanced", "active"])),
            "interests": ";".join(
                sorted(
                    rng.choice(
                        sorted(CATEGORIES), size=int(rng.integers(1, 4)), replace=False
                    )
                )
            ),
            "fitness_level": str(rng.choice(["low", "moderate", "high"])),
            "travel_companion": str(
                rng.choice(["solo", "couple", "friends", "family"])
            ),
            "preferred_season": str(rng.choice(SEASON_ORDER)),
        }
        user_effect = rng.normal(0, 0.3)
        for candidate_index in sorted(
            rng.choice(len(catalog), size=ratings_per_user, replace=False)
        ):
            destination = catalog[candidate_index]
            features = engineer_features(profile, destination)
            score = float(
                np.dot([features[column] for column in FEATURE_COLUMNS], weights)
            )
            rating = int(
                np.clip(
                    np.rint(
                        1
                        + 4 * score
                        + user_effect
                        + destination_effects[candidate_index]
                        + rng.normal(0, 0.65)
                    ),
                    1,
                    5,
                )
            )
            # Include common survey formatting variations to exercise normalization.
            rows.append(
                {
                    **profile,
                    "budget": f"NPR {profile['budget']:,}",
                    "trip_duration": f"{profile['trip_duration']} days",
                    "interests": profile["interests"].replace(";", ", "),
                    "preferred_destination": destination["name"],
                    "rating": rating,
                }
            )
    return pd.DataFrame(rows, columns=SURVEY_COLUMNS)
