"""Predict a candidate's relevance, or return the highest-scoring catalog entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from database.database import DEFAULT_DESTINATIONS_PATH, load_destinations
from src.machine_learning.model_utils import (
    DEFAULT_MODELS_DIR,
    CATEGORICAL_FEATURES,
    load_artifacts,
    model_inputs,
    positive_probability,
)
from src.preprocessing.features import COST_PROXIES_NPR, engineer_features
from src.preprocessing.preprocess import SURVEY_COLUMNS, preprocess_surveys

INPUT_ALIASES = {
    "duration": "trip_duration",
    "interest": "interests",
    "fitness": "fitness_level",
    "season": "preferred_season",
    "companion": "travel_companion",
}


def normalize_user_input(
    user_input: Mapping[str, Any], destinations: list[dict[str, Any]]
) -> tuple[dict[str, Any], Any]:
    """Adapt friendly input to Phase 2's contract, without creating a rating.

    Budget tiers map to Phase 2's provisional whole-trip NPR proxies. Missing
    travel_style defaults to balanced; missing travel_companion defaults to solo.
    The five preference fields in the user's example are required.
    """
    if not isinstance(user_input, Mapping):
        raise ValueError("user_input must be a mapping of travel preferences")
    supplied = dict(user_input)
    allowed = (
        set(SURVEY_COLUMNS[:9]) | set(INPUT_ALIASES) | {"destination", "destination_id"}
    )
    unknown = set(supplied) - allowed
    if unknown:
        raise ValueError(f"Unknown input fields: {', '.join(sorted(unknown))}")
    for alias, canonical in INPUT_ALIASES.items():
        if alias in supplied:
            if canonical in supplied:
                raise ValueError(f"Supply {alias} or {canonical}, not both")
            supplied[canonical] = supplied.pop(alias)
    if "destination" in supplied and "destination_id" in supplied:
        raise ValueError("Supply destination or destination_id, not both")
    requested_destination = supplied.pop(
        "destination", supplied.pop("destination_id", None)
    )
    missing = {
        "budget",
        "trip_duration",
        "interests",
        "fitness_level",
        "preferred_season",
    } - set(supplied)
    if missing:
        raise ValueError(f"Missing required preferences: {', '.join(sorted(missing))}")
    budget = supplied["budget"]
    if isinstance(budget, str) and budget.strip().casefold() in COST_PROXIES_NPR:
        supplied["budget"] = COST_PROXIES_NPR[budget.strip().casefold()]
    if isinstance(supplied["interests"], (list, tuple)):
        supplied["interests"] = ";".join(str(value) for value in supplied["interests"])
    profile = {
        "user_id": "prediction",
        "age": None,
        "travel_style": "balanced",
        "travel_companion": "solo",
        **supplied,
        "preferred_destination": None,
        "rating": None,
    }
    normalized, _ = preprocess_surveys(
        pd.DataFrame([profile], columns=SURVEY_COLUMNS), destinations
    )
    return normalized.iloc[0].to_dict(), requested_destination


def candidate_inputs(
    user_input: Mapping[str, Any], destinations: list[dict[str, Any]]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Use exactly the shared Phase 2 feature rules for every catalog candidate."""
    profile, requested = normalize_user_input(user_input, destinations)
    candidates = destinations
    if requested is not None:
        name = str(requested).strip().casefold()
        # The example's short city name refers to the catalog's Lakeside entry.
        aliases = {"pokhara": "pokhara lakeside"}
        name = aliases.get(name, name)
        candidates = [
            row
            for row in destinations
            if str(row["destination_id"]) == name or row["name"].casefold() == name
        ]
        if len(candidates) != 1:
            raise ValueError(f"Unknown or ambiguous destination: {requested!r}")
    rows = []
    for destination in candidates:
        context = {**destination, **profile}
        rows.append(
            {
                **engineer_features(profile, destination),
                **{column: context[column] for column in CATEGORICAL_FEATURES},
            }
        )
    return model_inputs(pd.DataFrame(rows)), candidates


def predict_destination(
    user_input: Mapping[str, Any],
    *,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
) -> dict[str, Any]:
    """Return {'destination': name, 'match_score': class-1 probability}.

    With destination/destination_id, score that candidate. Without one, score
    the catalog and return the highest probability, breaking ties by stable ID.
    Scores are uncalibrated model outputs; provenance is in model_metadata.json.
    """
    destinations = load_destinations(destinations_path)
    inputs, candidates = candidate_inputs(user_input, destinations)
    model, encoder, _ = load_artifacts(models_dir)
    # The saved model is also a complete Pipeline for direct use. Here we load
    # and use the separate encoder explicitly, then call only its classifier.
    encoded = encoder.transform(inputs)
    probabilities = positive_probability(model.named_steps["classifier"], encoded)
    best = min(
        range(len(candidates)),
        key=lambda index: (-probabilities[index], candidates[index]["destination_id"]),
    )
    return {
        "destination": candidates[best]["name"],
        "match_score": float(probabilities[best]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Predict a destination relevance score from a JSON preference file."
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        help="JSON object containing travel preferences; omit for the documented example",
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()
    try:
        user_input = (
            json.loads(args.input_json.read_text(encoding="utf-8"))
            if args.input_json
            else {
                "budget": "medium",
                "duration": "5 days",
                "interest": "adventure",
                "fitness": "moderate",
                "season": "autumn",
            }
        )
        print(
            json.dumps(
                predict_destination(user_input, models_dir=args.models_dir), indent=2
            )
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
