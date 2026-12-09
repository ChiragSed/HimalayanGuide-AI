"""Train Logistic Regression and tune the final Random Forest on held-out users."""

from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid

from src.machine_learning.evaluate import (
    METRIC_COLUMNS,
    evaluate_model,
    save_confusion_matrices,
)
from src.machine_learning.model_utils import (
    ARTIFACT_FILES,
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    file_sha256,
    load_training_data,
    make_pipeline,
    model_inputs,
    split_by_user,
)
from src.preprocessing.features import FEATURE_VERSION

RF_PARAMETER_GRID = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 8, 12, 20],
    "class_weight": [None, "balanced"],
}


def train_models(
    data_path: str | Path = DEFAULT_DATA_PATH,
    *,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    allow_synthetic: bool = False,
    n_jobs: int = 2,
    parameter_grid: dict[str, list[Any]] | None = None,
    progress: Callable[[str], None] | None = print,
) -> pd.DataFrame:
    """Fit on 70%, select RF settings on 15%, and test once on the final 15%.

    Saved models retain their training-only fit, so deployed artifacts are the
    exact ones evaluated on the test split. No refit includes validation/test.
    The optional parameter_grid supports isolated tests; CLI uses all 24 cases.
    """
    data_path = Path(data_path).resolve()
    models_dir, results_dir = Path(models_dir).resolve(), Path(results_dir).resolve()
    if models_dir == results_dir:
        raise ValueError("Model and results directories must be distinct")
    if not isinstance(n_jobs, int) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    input_hash = file_sha256(data_path)
    report_path = data_path.with_name("preprocessing_report.json")
    if report_path.exists():
        preprocessing_report = json.loads(report_path.read_text(encoding="utf-8"))
        if preprocessing_report.get("feature_version") != FEATURE_VERSION:
            raise ValueError(
                "Phase 2 feature version has changed; regenerate interactions before training"
            )
        expected_hash = preprocessing_report.get("output_sha256", {}).get(
            data_path.name
        )
        if expected_hash and expected_hash != input_hash:
            raise ValueError(
                "Interaction file differs from its Phase 2 report; regenerate Phase 2 outputs or use an explicitly separate dataset"
            )
    frame, data_summary = load_training_data(data_path, allow_synthetic=allow_synthetic)
    splits = split_by_user(frame, random_state=RANDOM_STATE)
    split_summary = {
        name: {
            "users": int(part["user_id"].nunique()),
            "rows": len(part),
            "positive": int(part["relevance"].eq(1).sum()),
            "negative": int(part["relevance"].eq(0).sum()),
        }
        for name, part in splits.items()
    }
    if progress:
        progress(
            f"Data source: {data_summary['data_source']}; rated pairs: {len(frame)}; split: {split_summary}"
        )
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    train_x, train_y = model_inputs(train), train["relevance"].astype(int)
    baseline = make_pipeline(
        LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        baseline.fit(train_x, train_y)

    candidates = list(
        ParameterGrid(RF_PARAMETER_GRID if parameter_grid is None else parameter_grid)
    )
    if not candidates:
        raise ValueError("At least one Random Forest parameter combination is required")
    best_model, best_key, best_params, best_index = None, None, None, None
    tuning_rows = []
    for index, parameters in enumerate(candidates, start=1):
        candidate = make_pipeline(
            RandomForestClassifier(
                **parameters, random_state=RANDOM_STATE, n_jobs=n_jobs
            )
        )
        candidate.fit(train_x, train_y)
        metrics, _ = evaluate_model(
            candidate, validation, model_name="random_forest", split="validation"
        )
        tuning_rows.append(
            {
                "candidate": index,
                "n_estimators": candidate.named_steps["classifier"].n_estimators,
                "max_depth": parameters.get("max_depth"),
                "class_weight": parameters.get("class_weight"),
                **{f"validation_{name}": metrics[name] for name in METRIC_COLUMNS},
            }
        )
        # Deterministic tie-break: F1, fewer trees, then shallower depth.
        key = (
            metrics["roc_auc"],
            metrics["f1_score"],
            -candidate.named_steps["classifier"].n_estimators,
            -(parameters.get("max_depth") or float("inf")),
        )
        if best_key is None or key > best_key:
            best_model, best_key, best_params, best_index = (
                candidate,
                key,
                parameters,
                index,
            )
        if progress:
            progress(
                f"RF {index:02d}/{len(candidates)} {parameters}: validation AUC={metrics['roc_auc']:.4f}, F1={metrics['f1_score']:.4f}"
            )
    if best_model is None:
        raise RuntimeError("No Random Forest was trained")
    models = {"logistic_regression": baseline, "random_forest": best_model}
    run_id = uuid.uuid4().hex
    rows, prediction_frames = [], []
    # Test predictions are made only after all hyperparameter selection is over.
    for name, model in models.items():
        model.training_run_id_ = run_id
        model.named_steps["preprocessor"].training_run_id_ = run_id
        for split_name, subset in (("validation", validation), ("test", test)):
            metrics, predictions = evaluate_model(
                model, subset, model_name=name, split=split_name
            )
            rows.append(
                {
                    **metrics,
                    "data_source": data_summary["data_source"],
                    "random_state": RANDOM_STATE,
                    "final_model": name == "random_forest",
                    "run_id": run_id,
                }
            )
            prediction_frames.append(predictions)
    results = pd.DataFrame(rows)
    tuning = pd.DataFrame(tuning_rows)
    tuning["selected"] = tuning["candidate"].eq(best_index)
    encoder = best_model.named_steps["preprocessor"]
    assignments = pd.concat(
        [
            subset[["user_id", "destination_id", "rating", "relevance"]].assign(
                split=name
            )
            for name, subset in splits.items()
        ],
        ignore_index=True,
    )
    versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    metadata = {
        "artifact_version": 1,
        "run_id": run_id,
        "feature_version": FEATURE_VERSION,
        "final_model": "random_forest",
        "random_state": RANDOM_STATE,
        "threshold": 0.5,
        "data_file": str(data_path),
        "data_sha256": input_hash,
        "data_summary": data_summary,
        "split_strategy": "70/15/15 by unique user_id; disjoint users; fixed random_state=42",
        "splits": split_summary,
        "fit_split": "train",
        "refit_on_validation": False,
        "model_features": list(MODEL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "encoded_features": encoder.get_feature_names_out().tolist(),
        "rf_candidates_tested": len(candidates),
        "best_random_forest_parameters": best_params,
        "selection_metric": "validation ROC-AUC; ties: F1, fewer trees, shallower depth",
        "final_model_reason": "Random Forest is the required final model and can learn nonlinear feature interactions; compare its measured test metrics with the baseline rather than assuming superiority.",
        "score_interpretation": "Uncalibrated estimated class-1 probability; synthetic training scores are demonstration results, not validated traveler satisfaction probabilities.",
        "versions": versions,
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    # Stage complete artifacts. The manifest is published last so loaders can
    # detect an interrupted run or mismatched encoder via hashes and run IDs.
    with (
        tempfile.TemporaryDirectory(
            prefix=".training-", dir=models_dir
        ) as model_stage_name,
        tempfile.TemporaryDirectory(
            prefix=".training-", dir=results_dir
        ) as result_stage_name,
    ):
        model_stage, result_stage = Path(model_stage_name), Path(result_stage_name)
        for name, model in models.items():
            joblib.dump(model, model_stage / f"{name}.pkl", compress=3)
        joblib.dump(encoder, model_stage / "encoder.pkl", compress=3)
        metadata["artifact_sha256"] = {
            name: file_sha256(model_stage / name) for name in ARTIFACT_FILES
        }
        results.to_csv(result_stage / "model_results.csv", index=False)
        tuning.to_csv(result_stage / "random_forest_tuning.csv", index=False)
        assignments.to_csv(result_stage / "split_assignments.csv", index=False)
        pd.concat(prediction_frames, ignore_index=True).to_csv(
            result_stage / "evaluation_predictions.csv", index=False
        )
        pd.DataFrame(
            {
                "feature": encoder.get_feature_names_out(),
                "importance": best_model.named_steps["classifier"].feature_importances_,
            }
        ).sort_values("importance", ascending=False).to_csv(
            result_stage / "feature_importance.csv", index=False
        )
        save_confusion_matrices(results, result_stage)
        metadata["result_sha256"] = {
            path.name: file_sha256(path)
            for path in result_stage.iterdir()
            if path.is_file()
        }
        (model_stage / "model_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        for path in result_stage.iterdir():
            if path.is_file():
                os.replace(path, results_dir / path.name)
        for filename in ARTIFACT_FILES:
            os.replace(model_stage / filename, models_dir / filename)
        os.replace(
            model_stage / "model_metadata.json", models_dir / "model_metadata.json"
        )
    if progress:
        progress(f"Selected Random Forest parameters: {best_params}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate HimalayanGuide AI's two relevance models."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicitly allow the Phase 2 demonstration dataset",
    )
    parser.add_argument("--n-jobs", type=int, default=2)
    args = parser.parse_args()
    try:
        results = train_models(
            args.data,
            models_dir=args.models_dir,
            results_dir=args.results_dir,
            allow_synthetic=args.allow_synthetic,
            n_jobs=args.n_jobs,
        )
        print(
            results[
                ["model", "split", *METRIC_COLUMNS, "samples", "data_source"]
            ].to_string(index=False)
        )
    except (OSError, ValueError, RuntimeError, ConvergenceWarning) as error:
        parser.exit(1, f"Training failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
