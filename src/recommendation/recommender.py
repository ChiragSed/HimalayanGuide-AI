"""Phase 4: turn saved Random Forest predictions into Top-K recommendations.

Run ``python -m src.recommendation.recommender`` for the example request.
An engine loads artifacts once, filters before inference, and performs no writes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from database.database import (
    DEFAULT_DESTINATIONS_PATH,
    load_destinations as read_destinations,
)
from src.machine_learning.model_utils import (
    CATEGORICAL_FEATURES,
    DEFAULT_MODELS_DIR,
    load_artifacts,
    model_inputs,
    positive_probability,
)
from src.machine_learning.predict import INPUT_ALIASES, normalize_user_input
from src.preprocessing.features import (
    COST_PROXIES_NPR,
    DIFFICULTY_REQUIREMENT,
    FITNESS_CAPACITY,
    engineer_features,
)
from src.preprocessing.preprocess import INTEREST_ALIASES, PROFILE_COLUMNS
from src.recommendation.explanation import generate_explanations
from src.recommendation.ranking import (
    ACTIVITY_CATEGORIES,
    destination_matching_score,
    preference_compatibility,
    rank_destinations,
    validate_top_k,
)

THEMED_STYLES = {
    "adventure": ("active", "Adventure"),
    "trekking": ("active", "Trekking"),
    "family": ("relaxed", "Family"),
}


def _interest_tokens(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        values = re.split(r"[;,|]", value)
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        raise ValueError(
            "interests must be a string or a list of category/activity names"
        )
    if not values:
        raise ValueError("At least one interest is required")
    tokens = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Every interest must be a nonempty string")
        token = " ".join(item.strip().casefold().split())
        if token in INTEREST_ALIASES:
            tokens.add(INTEREST_ALIASES[token])
        elif token in ACTIVITY_CATEGORIES:
            tokens.add(token)
        else:
            raise ValueError(
                f"Unknown interest {item!r}; use a destination category or supported activity tag"
            )
    return tuple(sorted(tokens))


def passes_constraints(
    profile: Mapping[str, Any], destination: Mapping[str, Any]
) -> bool:
    """Apply inclusive budget/duration limits and independent fitness/difficulty caps."""
    requirement = DIFFICULTY_REQUIREMENT[destination["difficulty"]]
    return (
        COST_PROXIES_NPR[destination["cost_level"]] <= float(profile["budget"])
        and int(destination["recommended_days"]) <= int(profile["trip_duration"])
        and requirement <= FITNESS_CAPACITY[profile["fitness_level"]]
        and requirement <= DIFFICULTY_REQUIREMENT[profile["max_difficulty"]]
        and profile["preferred_season"] in destination["best_season"].split(";")
    )


class RecommendationEngine:
    """Reuse one engine for multiple requests; preferences are local to each call.

    Paths default to the repository, independent of the current working directory.
    Missing, incompatible, or corrupted model artifacts raise an actionable error.
    """

    def __init__(
        self,
        *,
        models_dir: str | Path = DEFAULT_MODELS_DIR,
        destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.destinations_path = Path(destinations_path)
        self.load_destinations()
        self.load_model()

    def load_model(self) -> None:
        """Load the saved RF, encoder, and Phase 3 integrity/provenance manifest."""
        self.model, self.encoder, self.model_metadata = load_artifacts(self.models_dir)

    def load_destinations(self) -> None:
        """Load the catalog through Phase 1's schema and value validation."""
        self.destinations = read_destinations(self.destinations_path)

    def process_user_input(self, user_input: Mapping[str, Any]) -> dict[str, Any]:
        """Adapt categories/activities and themed styles to the trained contract.

        Required: budget, duration, interests, fitness_level, season (Phase 3
        aliases also work). Optional max_difficulty/difficulty tightens the
        fitness cap. The returned profile retains exact requested interests for
        ranking, alongside the category-only interests used by the saved model.
        """
        if not isinstance(user_input, Mapping) or any(
            not isinstance(key, str) for key in user_input
        ):
            raise ValueError(
                "user_input must be a mapping with string preference names"
            )
        supplied = dict(user_input)
        allowed = (
            set(PROFILE_COLUMNS) | set(INPUT_ALIASES) | {"difficulty", "max_difficulty"}
        )
        unknown = set(supplied) - allowed
        if unknown:
            raise ValueError(f"Unknown input fields: {', '.join(sorted(unknown))}")
        for alias, canonical in {
            **INPUT_ALIASES,
            "difficulty": "max_difficulty",
        }.items():
            if alias in supplied:
                if canonical in supplied:
                    raise ValueError(f"Supply {alias} or {canonical}, not both")
                supplied[canonical] = supplied.pop(alias)
        missing = {
            "budget",
            "trip_duration",
            "interests",
            "fitness_level",
            "preferred_season",
        } - set(supplied)
        if missing:
            raise ValueError(
                f"Missing required preferences: {', '.join(sorted(missing))}"
            )
        for field, value in supplied.items():
            if field != "interests" and isinstance(value, (Mapping, list, tuple, set)):
                raise ValueError(f"{field} must be a single value")
        requested = set(_interest_tokens(supplied["interests"]))
        style = str(supplied.get("travel_style", "balanced")).strip().casefold()
        if style in THEMED_STYLES:
            supplied["travel_style"], theme = THEMED_STYLES[style]
            requested.add(theme)
        # Broad categories are needed for the existing seven model features.
        # Exact activity evidence is retained separately for ranking/reasons.
        supplied["interests"] = sorted(
            {ACTIVITY_CATEGORIES.get(interest, interest) for interest in requested}
        )
        maximum = supplied.pop("max_difficulty", "challenging")
        if (
            not isinstance(maximum, str)
            or maximum.strip().casefold() not in DIFFICULTY_REQUIREMENT
        ):
            raise ValueError("max_difficulty must be easy, moderate, or challenging")
        normalized, _ = normalize_user_input(supplied, self.destinations)
        profile = {field: normalized[field] for field in PROFILE_COLUMNS}
        profile["age"] = None if pd.isna(profile["age"]) else int(profile["age"])
        profile["trip_duration"] = int(profile["trip_duration"])
        profile["budget"] = float(profile["budget"])
        profile["requested_interests"] = tuple(sorted(requested))
        profile["max_difficulty"] = maximum.strip().casefold()
        return profile

    def predict_destinations(
        self, user_input: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Return eligible candidates with component scores and grounded reasons.

        Accepts the same raw preferences as recommend(). Scores use [0, 1]; this
        diagnostic method keeps catalog order. Inference is one batch and uses
        exactly the feature rules and encoder fitted during Phase 3.
        """
        profile = self.process_user_input(user_input)
        candidates = [
            destination
            for destination in self.destinations
            if passes_constraints(profile, destination)
        ]
        if not candidates:
            return []
        features = [
            engineer_features(profile, destination) for destination in candidates
        ]
        rows = []
        for destination, feature_row in zip(candidates, features):
            context = {**destination, **profile}
            rows.append(
                {
                    **feature_row,
                    **{column: context[column] for column in CATEGORICAL_FEATURES},
                }
            )
        inputs = model_inputs(pd.DataFrame(rows))
        encoded = self.encoder.transform(inputs)
        probabilities = positive_probability(
            self.model.named_steps["classifier"], encoded
        )
        predictions = []
        for destination, feature_row, probability in zip(
            candidates, features, probabilities
        ):
            predictions.append(
                {
                    "destination_id": destination["destination_id"],
                    "destination": destination["name"],
                    "category": destination["category"],
                    "ml_score": float(probability),
                    "preference_compatibility": preference_compatibility(
                        profile, destination
                    ),
                    "destination_match": destination_matching_score(feature_row),
                    "reasons": generate_explanations(profile, destination),
                }
            )
        return predictions

    def recommend(
        self, user_input: Mapping[str, Any], top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Return up to K recommendations; match_score is a weighted 0-100 score.

        Empty eligibility returns []. Constraints are never relaxed to fill K.
        The composite score is not a calibrated probability or satisfaction rate.
        """
        limit = validate_top_k(top_k)
        ranked = rank_destinations(self.predict_destinations(user_input), limit)
        return [
            {
                "destination": row["destination"],
                "match_score": round(100 * row["final_score"], 2),
                "category": row["category"],
                "reasons": row["reasons"],
            }
            for row in ranked
        ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Recommend Nepal destinations using saved RF predictions and travel constraints."
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        help="Preference JSON file; omit for the adventure example",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--destinations", type=Path, default=DEFAULT_DESTINATIONS_PATH)
    args = parser.parse_args()
    try:
        user_input = (
            json.loads(args.input_json.read_text(encoding="utf-8-sig"))
            if args.input_json
            else {
                "budget": "medium",
                "duration": 5,
                "travel_style": "adventure",
                "interests": ["trekking", "photography"],
                "fitness_level": "moderate",
                "travel_companion": "friends",
                "season": "autumn",
            }
        )
        validate_top_k(args.top_k)
        engine = RecommendationEngine(
            models_dir=args.models_dir, destinations_path=args.destinations
        )
        print(
            json.dumps(
                engine.recommend(user_input, args.top_k), indent=2, allow_nan=False
            )
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Recommendation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
