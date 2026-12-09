"""Shared data contracts, preprocessing, user splits, and artifact loading."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from database.database import PROJECT_ROOT
from src.preprocessing.features import FEATURE_COLUMNS, FEATURE_VERSION

RANDOM_STATE = 42
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "user_destination_interactions.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
NUMERIC_FEATURES = tuple(FEATURE_COLUMNS)
CATEGORICAL_FEATURES = (
    "travel_style",
    "fitness_level",
    "travel_companion",
    "preferred_season",
    "region",
    "category",
    "difficulty",
    "cost_level",
)
MODEL_FEATURES = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
ARTIFACT_FILES = ("random_forest.pkl", "logistic_regression.pkl", "encoder.pkl")
RUNTIME_ARTIFACT_FILES = ("random_forest.pkl", "encoder.pkl")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only prediction-time fields, retaining missing cells for imputers.

    Required columns cannot be omitted. Invalid numeric strings, infinity, and
    out-of-range matching scores are errors rather than missing observations.
    """
    missing = set(MODEL_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model feature columns: {', '.join(sorted(missing))}")
    result = frame.loc[:, MODEL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        series = result[column].map(
            lambda value: (
                np.nan
                if pd.isna(value) or (isinstance(value, str) and not value.strip())
                else value
            )
        )
        result[column] = pd.to_numeric(series, errors="raise").astype(float)
        values = result[column].dropna().to_numpy()
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(
                f"{column} must be missing or a finite matching score in [0, 1]"
            )
    for column in CATEGORICAL_FEATURES:
        result[column] = (
            result[column]
            .map(
                lambda value: (
                    np.nan
                    if pd.isna(value) or not str(value).strip()
                    else str(value).strip().casefold()
                )
            )
            .astype(object)
        )
    return result


def load_training_data(
    csv_path: str | Path = DEFAULT_DATA_PATH, *, allow_synthetic: bool = False
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep rated pairs, derive relevance from rating, and verify stored labels.

    Unrated pairs never receive a zero label. Missing features are imputed later
    inside each model's training-only Pipeline. Ratings/IDs/provenance never
    become input features. Mixed survey/synthetic batches are rejected.
    """
    frame = pd.read_csv(csv_path, dtype={"user_id": str}, keep_default_na=False)
    required = {
        "user_id",
        "destination_id",
        "rating",
        "relevance",
        "data_source",
        "label_source",
        *MODEL_FEATURES,
    }
    if frame.columns.duplicated().any() or not required <= set(frame.columns):
        raise ValueError(
            f"Interaction CSV is missing required columns: {sorted(required - set(frame.columns))}"
        )
    if frame.empty:
        raise ValueError(
            "No interactions found; run Phase 2 with rated responses first"
        )
    frame["user_id"] = frame["user_id"].astype(str).str.strip()
    if frame["user_id"].eq("").any():
        raise ValueError("Every interaction must have a user_id for grouped splitting")
    destination_ids = pd.to_numeric(frame["destination_id"], errors="raise")
    if (
        destination_ids.isna().any()
        or not np.isfinite(destination_ids).all()
        or not destination_ids.ge(1).all()
        or not destination_ids.mod(1).eq(0).all()
    ):
        raise ValueError("destination_id must be a positive integer")
    frame["destination_id"] = destination_ids.astype(int)
    if frame.duplicated(["user_id", "destination_id"]).any():
        raise ValueError(
            "Duplicate user-destination interactions must be resolved in Phase 2"
        )
    sources = set(frame["data_source"])
    if len(sources) != 1 or not sources <= {"survey", "synthetic"}:
        raise ValueError(
            "Train on one explicit data source: survey or synthetic; do not mix them"
        )
    data_source = next(iter(sources))
    if data_source == "synthetic" and not allow_synthetic:
        raise ValueError(
            "This is synthetic data; pass --allow-synthetic for demonstration training"
        )
    if (
        data_source == "survey"
        and frame["user_id"].str.upper().str.startswith("SYN-").any()
    ):
        raise ValueError("SYN- users cannot be marked as collected survey data")
    rating = pd.to_numeric(
        frame["rating"].map(lambda value: np.nan if not str(value).strip() else value),
        errors="raise",
    )
    relevance = pd.to_numeric(
        frame["relevance"].map(
            lambda value: np.nan if not str(value).strip() else value
        ),
        errors="raise",
    )
    rated = rating.notna()
    if not rating[rated].isin([1, 2, 3, 4, 5]).all():
        raise ValueError("Ratings must be integers from 1 to 5")
    if relevance[~rated].notna().any():
        raise ValueError("Unrated destinations must not have relevance labels")
    expected = rating[rated].ge(4).astype(int)
    supplied = relevance[rated].notna()
    if not relevance[rated][supplied].eq(expected[supplied]).all():
        raise ValueError("Stored relevance disagrees with rating >= 4")
    expected_source = (
        "synthetic_rating" if data_source == "synthetic" else "survey_rating"
    )
    if (
        not frame.loc[rated, "label_source"].eq(expected_source).all()
        or not frame.loc[~rated, "label_source"].eq("unrated").all()
    ):
        raise ValueError(
            "Rating provenance does not match data_source or missing ratings"
        )
    labeled = frame.loc[rated].copy()
    labeled["rating"] = rating[rated].astype(int)
    labeled["relevance"] = expected
    # Validate feature cells before splitting, without learning any parameters.
    inputs = model_inputs(labeled)
    labeled[list(MODEL_FEATURES)] = inputs
    labeled = labeled.sort_values(["user_id", "destination_id"]).reset_index(drop=True)
    if labeled["relevance"].nunique() != 2:
        raise ValueError(
            "Rated data must contain both relevance classes before classifier training"
        )
    return labeled, {
        "input_rows": len(frame),
        "rated_rows": len(labeled),
        "excluded_unrated_rows": int((~rated).sum()),
        "users": int(labeled["user_id"].nunique()),
        "data_source": data_source,
        "missing_features": {
            name: int(labeled[name].isna().sum()) for name in MODEL_FEATURES
        },
        "derived_missing_labels": int(relevance[rated].isna().sum()),
    }


def split_by_user(
    frame: pd.DataFrame, *, random_state: int = RANDOM_STATE
) -> dict[str, pd.DataFrame]:
    """70/15/15 by unique users; exact row ratios when each user has equal rows.

    Integer group counts avoid floating-point rounding in the second split.
    No retries based on metrics or test outcomes are performed.
    """
    users = frame["user_id"].nunique()
    if users < 7:
        raise ValueError(
            "At least seven rated users are required for a 70/15/15 group split"
        )
    held_out_users = max(1, int(math.floor(users * 0.15 + 0.5)))
    remaining_index, test_index = next(
        GroupShuffleSplit(
            n_splits=1, test_size=held_out_users, random_state=random_state
        ).split(frame, groups=frame["user_id"])
    )
    remaining = frame.iloc[remaining_index]
    train_index, validation_index = next(
        GroupShuffleSplit(
            n_splits=1, test_size=held_out_users, random_state=random_state
        ).split(remaining, groups=remaining["user_id"])
    )
    splits = {
        "train": remaining.iloc[train_index].reset_index(drop=True),
        "validation": remaining.iloc[validation_index].reset_index(drop=True),
        "test": frame.iloc[test_index].reset_index(drop=True),
    }
    for name, subset in splits.items():
        if subset["relevance"].nunique() != 2:
            raise ValueError(
                f"The fixed {name} split has only one class; collect more rated users to evaluate ROC-AUC"
            )
    groups = [set(subset["user_id"]) for subset in splits.values()]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("User overlap detected between splits")
    return splits


def make_preprocessor() -> ColumnTransformer:
    """Train-only imputation/scaling and one-hot encoding for context fields."""
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__missing__",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_pipeline(classifier: Any) -> Pipeline:
    return Pipeline([("preprocessor", make_preprocessor()), ("classifier", classifier)])


def positive_probability(model: Any, inputs: Any) -> np.ndarray:
    """Locate the relevant class by label, never assume predict_proba order."""
    classes = np.asarray(model.classes_)
    positions = np.flatnonzero(classes == 1)
    if len(positions) != 1:
        raise ValueError("Model must contain relevance class 1")
    probabilities = np.asarray(model.predict_proba(inputs))[:, positions[0]]
    if (
        not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Model returned invalid probabilities")
    return probabilities


def load_artifacts(
    models_dir: str | Path = DEFAULT_MODELS_DIR,
) -> tuple[Pipeline, ColumnTransformer, dict[str, Any]]:
    """Load locally trained RF and encoder after manifest/hash/version checks.

    Joblib deserialization is for trusted project artifacts only. The manifest
    detects mixed or incomplete runs; it is not a signature for untrusted files.
    """
    directory = Path(models_dir)
    manifest_path = directory / "model_metadata.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "No trained model manifest found. Run python -m src.machine_learning.train_model first"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("artifact_version") != 1
        or manifest.get("feature_version") != FEATURE_VERSION
    ):
        raise ValueError("Model feature contract is incompatible; retrain the models")
    if manifest.get("model_features") != list(MODEL_FEATURES):
        raise ValueError("Model input columns have changed; retrain the models")
    if manifest.get("versions", {}).get("scikit_learn") != sklearn.__version__:
        raise ValueError(
            "scikit-learn version differs from the training environment; use requirements.txt or retrain"
        )
    # The baseline is a training/evaluation output, never an inference dependency.
    # Keep the same integrity checks for every artifact that is deserialized.
    for filename in RUNTIME_ARTIFACT_FILES:
        path = directory / filename
        if not path.exists() or file_sha256(path) != manifest.get(
            "artifact_sha256", {}
        ).get(filename):
            raise ValueError(
                f"Missing or mismatched artifact {filename}; rerun training"
            )
    model = joblib.load(directory / "random_forest.pkl")
    encoder = joblib.load(directory / "encoder.pkl")
    if not isinstance(model, Pipeline) or not isinstance(encoder, ColumnTransformer):
        raise ValueError("Expected a fitted model Pipeline and ColumnTransformer")
    run_id = manifest["run_id"]
    if (
        getattr(model, "training_run_id_", None) != run_id
        or getattr(encoder, "training_run_id_", None) != run_id
    ):
        raise ValueError("Model and encoder belong to different training runs")
    if (
        len(encoder.get_feature_names_out())
        != model.named_steps["classifier"].n_features_in_
    ):
        raise ValueError("Encoder output does not match the model input width")
    return model, encoder, manifest
