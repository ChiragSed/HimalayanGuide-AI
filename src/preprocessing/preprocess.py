"""Phase 2: normalize survey responses and create user-destination interactions.

Run ``python -m src.preprocessing.preprocess --help`` for the CLI. All outputs
are derived from explicit input; this module never writes to SQLite or trains
a model. Unrated candidates retain missing rating/relevance values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database.database import (
    CATEGORIES,
    DEFAULT_DESTINATIONS_PATH,
    PROJECT_ROOT,
    load_destinations,
)
from src.preprocessing.features import (
    COST_PROXIES_NPR,
    FEATURE_COLUMNS,
    FEATURE_VERSION,
    engineer_features,
)

PROFILE_COLUMNS = (
    "user_id",
    "age",
    "budget",
    "trip_duration",
    "travel_style",
    "interests",
    "fitness_level",
    "travel_companion",
    "preferred_season",
)
SURVEY_COLUMNS = (*PROFILE_COLUMNS, "preferred_destination", "rating")
DESTINATION_CONTEXT = (
    "region",
    "category",
    "activities",
    "difficulty",
    "cost_level",
    "best_season",
    "recommended_days",
)
INTERACTION_COLUMNS = (
    "user_id",
    "destination_id",
    *PROFILE_COLUMNS[1:],
    "destination_name",
    *DESTINATION_CONTEXT,
    *FEATURE_COLUMNS,
    "rating",
    "relevance",
    "data_source",
    "label_source",
)
OUTPUT_FILENAMES = (
    "user_preferences.csv",
    "user_destination_interactions.csv",
    "preprocessing_report.json",
)

ALIASES = {
    "travel_style": {
        "relaxed": "relaxed",
        "relaxing": "relaxed",
        "balanced": "balanced",
        "active": "active",
    },
    "fitness_level": {
        "low": "low",
        "beginner": "low",
        "moderate": "moderate",
        "medium": "moderate",
        "high": "high",
        "fit": "high",
    },
    "travel_companion": {
        "solo": "solo",
        "alone": "solo",
        "couple": "couple",
        "partner": "couple",
        "friends": "friends",
        "family": "family",
    },
    "preferred_season": {
        "spring": "spring",
        "summer": "summer",
        "monsoon": "summer",
        "autumn": "autumn",
        "fall": "autumn",
        "winter": "winter",
    },
}
INTEREST_ALIASES = {category.casefold(): category for category in CATEGORIES}
INTEREST_ALIASES.update(
    {"cultural": "Culture", "religion": "Religious", "religious sites": "Religious"}
)


class SurveyValidationError(ValueError):
    """Contains actionable input errors instead of silently dropping rows."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        preview = "\n".join(errors[:20])
        if len(errors) > 20:
            preview += f"\n... and {len(errors) - 20} more errors"
        super().__init__(preview)


@dataclass
class PreprocessingResult:
    preferences: pd.DataFrame
    interactions: pd.DataFrame
    report: dict[str, Any]


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).strip().split())


def _number(
    value: Any,
    field: str,
    minimum: float,
    maximum: float,
    *,
    optional: bool = False,
    integer: bool = False,
) -> int | float | None:
    text = _text(value)
    if not text and optional:
        return None
    if field == "budget":
        text = re.sub(r"^(?:NPR\s*|Rs\.?\s*)", "", text, flags=re.IGNORECASE)
        # Accept ordinary and South Asian thousands grouping; reject 3,00 and ranges.
        if "," in text:
            if not re.fullmatch(
                r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3})(?:\.\d+)?", text
            ):
                raise ValueError("budget has invalid thousands separators")
            text = text.replace(",", "")
    elif field == "trip_duration":
        text = re.sub(r"\s+days?$", "", text, flags=re.IGNORECASE)
    if not re.fullmatch(r"\d+(?:\.\d+)?", text):
        raise ValueError(
            f"{field} must be a numeric {'integer' if integer else 'value'}"
        )
    number = float(text)
    if (
        not math.isfinite(number)
        or not minimum <= number <= maximum
        or (integer and not number.is_integer())
    ):
        raise ValueError(
            f"{field} must be {'an integer ' if integer else ''}between {minimum:g} and {maximum:g}"
        )
    return int(number) if integer else number


def _interests(value: Any) -> str:
    tokens = re.split(r"[;,|]", _text(value))
    categories = set()
    for token in tokens:
        key = token.strip().casefold()
        if key not in INTEREST_ALIASES:
            raise ValueError(
                f"unknown interest {token!r}; use the eight destination categories"
            )
        categories.add(INTEREST_ALIASES[key])
    return ";".join(sorted(categories))


def _destination_id(
    value: Any, by_id: dict[int, dict], by_name: dict[str, int]
) -> int | None:
    text = _text(value)
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        destination_id = int(text.split(".", 1)[0])
        if destination_id in by_id:
            return destination_id
    elif text.casefold() in by_name:
        return by_name[text.casefold()]
    raise ValueError(
        f"unknown preferred_destination {text!r}; use a catalog ID or exact name"
    )


def read_survey(csv_path: str | Path) -> pd.DataFrame:
    """Read all cells as strings so leading-zero user IDs are preserved."""
    rows = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(SURVEY_COLUMNS) or set(fields) != set(SURVEY_COLUMNS):
            raise SurveyValidationError(
                [f"Expected exactly these columns: {', '.join(SURVEY_COLUMNS)}"]
            )
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise SurveyValidationError(
                    [f"CSV line {reader.line_num}: missing or extra columns"]
                )
            rows.append(row)
    return pd.DataFrame(rows, columns=SURVEY_COLUMNS)


def preprocess_surveys(
    raw: pd.DataFrame, destinations: list[dict[str, Any]]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize the 11 survey columns and validate every response.

    Age, preferred_destination, and rating may be blank. A rating requires a
    destination. A user may rate several destinations with one consistent trip
    profile. Exact normalized duplicate rows are removed and counted. Conflicting
    profiles/ratings fail; there is no averaging, guessing, or imputation.
    """
    if len(raw.columns) != len(SURVEY_COLUMNS) or set(raw.columns) != set(
        SURVEY_COLUMNS
    ):
        raise SurveyValidationError(
            [f"Expected exactly these columns: {', '.join(SURVEY_COLUMNS)}"]
        )
    by_id = {row["destination_id"]: row for row in destinations}
    by_name = {
        _text(row["name"]).casefold(): row["destination_id"] for row in destinations
    }
    if (
        not by_id
        or len(by_id) != len(destinations)
        or len(by_name) != len(destinations)
    ):
        raise ValueError(
            "Use a nonempty, validated destination catalog with unique IDs and names"
        )
    normalized = []
    errors = []
    for row_number, raw_row in enumerate(raw.to_dict("records"), start=2):
        try:
            user_id = _text(raw_row["user_id"])
            if not user_id or len(user_id) > 128:
                raise ValueError(
                    "user_id is required and must contain at most 128 characters"
                )
            row = {
                "user_id": user_id,
                "age": _number(
                    raw_row["age"], "age", 1, 120, optional=True, integer=True
                ),
                "budget": _number(raw_row["budget"], "budget", 0, 1_000_000_000),
                "trip_duration": _number(
                    raw_row["trip_duration"], "trip_duration", 1, 90, integer=True
                ),
                "interests": _interests(raw_row["interests"]),
            }
            for field, aliases in ALIASES.items():
                key = _text(raw_row[field]).casefold()
                if key not in aliases:
                    raise ValueError(
                        f"{field} must be one of {', '.join(sorted(set(aliases.values())))}"
                    )
                row[field] = aliases[key]
            row["preferred_destination"] = _destination_id(
                raw_row["preferred_destination"], by_id, by_name
            )
            row["rating"] = _number(
                raw_row["rating"], "rating", 1, 5, optional=True, integer=True
            )
            if row["rating"] is not None and row["preferred_destination"] is None:
                raise ValueError("rating requires a preferred_destination")
            normalized.append(row)
        except ValueError as error:
            errors.append(f"Survey row {row_number}: {error}")
    if errors:
        raise SurveyValidationError(errors)
    cleaned = pd.DataFrame(normalized, columns=SURVEY_COLUMNS)
    for field in ("age", "trip_duration", "preferred_destination", "rating"):
        cleaned[field] = cleaned[field].astype("Int64")
    cleaned["budget"] = cleaned["budget"].astype(float)
    before = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    for user_id, responses in cleaned.groupby("user_id", sort=True):
        for field in PROFILE_COLUMNS[1:]:
            if responses[field].nunique(dropna=False) > 1:
                errors.append(
                    f"User {user_id!r}: conflicting {field}; use one trip profile per user in this dataset"
                )
        for destination_id, ratings in responses.dropna(subset=["rating"]).groupby(
            "preferred_destination"
        ):
            if ratings["rating"].nunique() > 1:
                errors.append(
                    f"User {user_id!r}, destination {destination_id}: conflicting ratings"
                )
    if errors:
        raise SurveyValidationError(errors)
    cleaned = cleaned.sort_values(
        ["user_id", "preferred_destination", "rating"], na_position="last"
    ).reset_index(drop=True)
    return cleaned, {
        "input_rows": len(raw),
        "normalized_rows": len(cleaned),
        "duplicates_removed": before - len(cleaned),
    }


def build_interactions(
    preferences: pd.DataFrame,
    destinations: list[dict[str, Any]],
    *,
    data_source: str = "survey",
) -> pd.DataFrame:
    """Create one candidate per unique user and destination, retaining observed labels.

    A selected destination without a rating does not become a positive label;
    unselected destinations do not become negatives. Synthetic provenance must
    be explicitly requested and is recorded on every output row.
    """
    if data_source not in {"survey", "synthetic"}:
        raise ValueError("data_source must be survey or synthetic")
    # Also validate direct API callers rather than trusting arbitrary DataFrames.
    preferences, _ = preprocess_surveys(preferences, destinations)
    if (
        data_source == "survey"
        and preferences["user_id"].str.upper().str.startswith("SYN-").any()
    ):
        raise ValueError(
            "SYN- user IDs are reserved for synthetic data; use data_source='synthetic'"
        )
    rows = []
    for user_id, responses in preferences.groupby("user_id", sort=True):
        profile = responses.iloc[0].to_dict()
        ratings = {
            int(row["preferred_destination"]): int(row["rating"])
            for row in responses.dropna(subset=["rating"]).to_dict("records")
        }
        for destination in sorted(destinations, key=lambda row: row["destination_id"]):
            rating = ratings.get(destination["destination_id"])
            rows.append(
                {
                    **{field: profile[field] for field in PROFILE_COLUMNS},
                    "destination_id": destination["destination_id"],
                    "destination_name": destination["name"],
                    **{field: destination[field] for field in DESTINATION_CONTEXT},
                    **engineer_features(profile, destination),
                    "rating": rating,
                    "relevance": int(rating >= 4) if rating is not None else None,
                    "data_source": data_source,
                    "label_source": (
                        (
                            "synthetic_rating"
                            if data_source == "synthetic"
                            else "survey_rating"
                        )
                        if rating is not None
                        else "unrated"
                    ),
                }
            )
    result = pd.DataFrame(rows, columns=INTERACTION_COLUMNS)
    for field in (
        "destination_id",
        "age",
        "trip_duration",
        "recommended_days",
        "rating",
        "relevance",
    ):
        result[field] = result[field].astype("Int64")
    for field in ("budget", *FEATURE_COLUMNS):
        result[field] = result[field].astype(float)
    return result


def training_data(
    interactions: pd.DataFrame, *, allow_synthetic: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return X (only the seven features), y, and user groups for later training.

    Drops unrated candidates. Raises for synthetic data unless explicitly opted
    in. Fits nothing and creates no train/test split or trained artifact.
    """
    required = {
        "user_id",
        "destination_id",
        "rating",
        "relevance",
        "data_source",
        "label_source",
        *FEATURE_COLUMNS,
    }
    if not required <= set(interactions.columns):
        raise ValueError(
            "Interaction data is missing required training/provenance columns"
        )
    if not interactions["data_source"].isin(["survey", "synthetic"]).all():
        raise ValueError("Unknown or missing data_source")
    if (
        interactions["user_id"].isna().any()
        or interactions["user_id"].map(_text).eq("").any()
    ):
        raise ValueError("Every interaction needs a user_id for grouped evaluation")
    marked_synthetic = (
        interactions["user_id"].astype(str).str.upper().str.startswith("SYN-")
    )
    if (marked_synthetic & interactions["data_source"].eq("survey")).any():
        raise ValueError("SYN- user IDs cannot be labeled as collected survey data")
    if not allow_synthetic and interactions["data_source"].eq("synthetic").any():
        raise ValueError(
            "Synthetic data requires allow_synthetic=True; results are demonstration-only"
        )
    if interactions.duplicated(["user_id", "destination_id"]).any():
        raise ValueError("Interaction pairs must be unique")
    if interactions["rating"].isna().ne(interactions["relevance"].isna()).any():
        raise ValueError("rating and relevance must be missing together")
    labeled = interactions.loc[interactions["rating"].notna()].copy()
    if (
        not interactions.loc[interactions["rating"].isna(), "label_source"]
        .eq("unrated")
        .all()
    ):
        raise ValueError("Unrated rows must have label_source=unrated")
    ratings = pd.to_numeric(labeled["rating"], errors="raise")
    relevance = pd.to_numeric(labeled["relevance"], errors="raise")
    if (
        not ratings.isin([1, 2, 3, 4, 5]).all()
        or not relevance.eq(ratings.ge(4).astype(int)).all()
    ):
        raise ValueError(
            "Labels must use integer ratings 1..5 and relevance = (rating >= 4)"
        )
    expected_sources = labeled["data_source"].map(
        {"survey": "survey_rating", "synthetic": "synthetic_rating"}
    )
    if not labeled["label_source"].eq(expected_sources).all():
        raise ValueError("label_source does not match data_source")
    values = interactions.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Features must be finite and between zero and one")
    return (
        labeled.loc[:, FEATURE_COLUMNS].astype(float).reset_index(drop=True),
        relevance.astype(int).reset_index(drop=True),
        labeled["user_id"].reset_index(drop=True),
    )


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.10g").encode(
        "utf-8"
    )


def _publish(output_dir: Path, artifacts: dict[str, bytes]) -> None:
    """Stage complete files, atomically replace each, and publish the report last.

    The report contains hashes so consumers can detect an interrupted multi-file
    publication. Raw input files are never published by this function.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".preprocessing-", dir=output_dir
    ) as staging:
        for name, content in artifacts.items():
            (Path(staging) / name).write_bytes(content)
        for name in artifacts:
            os.replace(Path(staging) / name, output_dir / name)


def run_pipeline(
    input_path: str | Path,
    *,
    destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
    output_dir: str | Path = PROJECT_ROOT / "data",
    data_source: str = "survey",
    generation: dict[str, Any] | None = None,
) -> PreprocessingResult:
    """Validate all data, build interactions, then publish CSVs and a JSON report."""
    input_path = Path(input_path).resolve()
    destinations_path = Path(destinations_path).resolve()
    output_dir = Path(output_dir).resolve()
    outputs = {(output_dir / filename).resolve() for filename in OUTPUT_FILENAMES}
    if input_path in outputs or destinations_path in outputs:
        raise ValueError(
            "Input/catalog paths must differ from output paths; preserve the raw survey"
        )
    destinations = load_destinations(destinations_path)
    raw = read_survey(input_path)
    preferences, cleaning = preprocess_surveys(raw, destinations)
    interactions = build_interactions(
        preferences, destinations, data_source=data_source
    )
    training_data(interactions, allow_synthetic=True)
    labels = interactions["relevance"].dropna()
    warnings = []
    if data_source == "synthetic":
        warnings.append(
            "Synthetic demonstration data: performance on these labels is not evidence of traveler satisfaction."
        )
    if len(labels) == 0:
        warnings.append("No rated interactions are available for supervised training.")
    elif labels.nunique() < 2:
        warnings.append(
            "Only one relevance class is present; collect both positive and negative ratings before classifier training."
        )
    if preferences["user_id"].nunique() < 2:
        warnings.append(
            "At least two independent users are needed for a user-group train/test split."
        )
    artifacts = {
        "user_preferences.csv": _csv_bytes(preferences),
        "user_destination_interactions.csv": _csv_bytes(interactions),
    }
    report = {
        "schema_version": 1,
        "feature_version": FEATURE_VERSION,
        "data_source": data_source,
        "generation": generation,
        "input_file": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "catalog_file": str(destinations_path),
        "catalog_sha256": hashlib.sha256(destinations_path.read_bytes()).hexdigest(),
        "cleaning": cleaning,
        "users": int(preferences["user_id"].nunique()),
        "destinations": len(destinations),
        "interaction_rows": len(interactions),
        "rated_interactions": int(labels.size),
        "unrated_interactions": int(interactions["rating"].isna().sum()),
        "positive_labels": int(labels.eq(1).sum()),
        "negative_labels": int(labels.eq(0).sum()),
        "missing_ages": int(preferences.drop_duplicates("user_id")["age"].isna().sum()),
        "features": list(FEATURE_COLUMNS),
        "cost_proxies_npr": COST_PROXIES_NPR,
        "split_group": "user_id",
        "output_sha256": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in artifacts.items()
        },
        "warnings": warnings,
    }
    artifacts["preprocessing_report.json"] = (
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _publish(output_dir, artifacts)
    return PreprocessingResult(preferences, interactions, report)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Normalize travel surveys and build destination interactions."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--input", type=Path, help="Raw survey CSV; preserved without modification"
    )
    source.add_argument(
        "--demo",
        action="store_true",
        help="Generate an explicitly synthetic demonstration survey",
    )
    parser.add_argument("--destinations", type=Path, default=DEFAULT_DESTINATIONS_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--source-type",
        choices=["survey", "synthetic"],
        default="survey",
        help="Provenance for --input; --demo always uses synthetic",
    )
    parser.add_argument(
        "--users", type=int, default=120, help="Synthetic users (demo only)"
    )
    parser.add_argument(
        "--ratings-per-user",
        type=int,
        default=12,
        help="Synthetic rated destinations per user (demo only)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for demo generation"
    )
    args = parser.parse_args()
    try:
        generation = None
        if args.demo:
            from src.preprocessing.synthetic import generate_synthetic_survey

            # Do not overwrite an established collected-survey dataset with demo outputs.
            existing = args.output_dir / "user_preferences.csv"
            if existing.exists() and existing.stat().st_size:
                current = read_survey(existing)
                if not current["user_id"].str.upper().str.startswith("SYN-").all():
                    raise ValueError(
                        "Demo would replace survey data; choose a different --output-dir"
                    )
            destinations = load_destinations(args.destinations)
            demo = generate_synthetic_survey(
                destinations,
                users=args.users,
                ratings_per_user=args.ratings_per_user,
                seed=args.seed,
            )
            input_path = args.output_dir / "raw" / "synthetic_survey.csv"
            input_path.parent.mkdir(parents=True, exist_ok=True)
            if input_path.exists() and input_path.stat().st_size:
                previous = read_survey(input_path)
                if not previous["user_id"].str.upper().str.startswith("SYN-").all():
                    raise ValueError(
                        "Refusing to overwrite nonsynthetic raw survey data"
                    )
            _publish(input_path.parent, {input_path.name: _csv_bytes(demo)})
            source_type = "synthetic"
            generation = {
                "method": "feature-based simulation with user/destination effects and noise",
                "seed": args.seed,
                "users": args.users,
                "ratings_per_user": args.ratings_per_user,
            }
        else:
            input_path, source_type = args.input, args.source_type
        result = run_pipeline(
            input_path,
            destinations_path=args.destinations,
            output_dir=args.output_dir,
            data_source=source_type,
            generation=generation,
        )
        print(json.dumps(result.report, indent=2, ensure_ascii=False))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
