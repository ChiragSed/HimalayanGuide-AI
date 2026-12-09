"""Leakage checks, artifact round trips, and inference contracts for Phase 3."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from database.database import load_destinations
from src.machine_learning.evaluate import classification_metrics
from src.machine_learning.model_utils import (
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    load_artifacts,
    load_training_data,
    make_preprocessor,
    model_inputs,
    positive_probability,
    split_by_user,
)
from src.machine_learning.predict import (
    candidate_inputs,
    normalize_user_input,
    predict_destination,
)
from src.machine_learning.train_model import RF_PARAMETER_GRID, train_models
from src.preprocessing.features import engineer_features

EXAMPLE = {
    "budget": "medium",
    "duration": "5 days",
    "interest": "adventure",
    "fitness": "moderate",
    "season": "autumn",
}


class TrainingDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, cls.summary = load_training_data(allow_synthetic=True)

    def altered_csv(self, frame):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "interactions.csv"
        frame.to_csv(path, index=False)
        return path

    def test_synthetic_opt_in_and_unrated_exclusion(self):
        with self.assertRaisesRegex(ValueError, "synthetic"):
            load_training_data()
        self.assertEqual(self.summary["rated_rows"], 1440)
        self.assertEqual(self.summary["excluded_unrated_rows"], 5760)
        self.assertTrue(
            self.frame["relevance"].eq(self.frame["rating"].ge(4).astype(int)).all()
        )

    def test_missing_labels_are_derived_but_wrong_labels_fail(self):
        modified = self.frame.copy()
        modified["relevance"] = modified["relevance"].astype(float)
        modified.loc[0, "relevance"] = np.nan
        loaded, summary = load_training_data(
            self.altered_csv(modified), allow_synthetic=True
        )
        self.assertEqual(summary["derived_missing_labels"], 1)
        self.assertEqual(loaded.loc[0, "relevance"], int(loaded.loc[0, "rating"] >= 4))
        modified.loc[0, "relevance"] = 1 - int(modified.loc[0, "rating"] >= 4)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            load_training_data(self.altered_csv(modified), allow_synthetic=True)

    def test_missing_features_remain_missing_until_pipeline_fit(self):
        modified = self.frame.copy()
        modified.loc[0, "budget_match"] = np.nan
        modified.loc[0, "category"] = ""
        loaded, summary = load_training_data(
            self.altered_csv(modified), allow_synthetic=True
        )
        self.assertTrue(pd.isna(loaded.loc[0, "budget_match"]))
        self.assertTrue(pd.isna(loaded.loc[0, "category"]))
        self.assertEqual(summary["missing_features"]["budget_match"], 1)

    def test_duplicate_pairs_and_mixed_provenance_are_rejected(self):
        cases = [pd.concat([self.frame, self.frame.iloc[[0]]], ignore_index=True)]
        mixed = self.frame.copy()
        mixed.loc[0, "data_source"] = "survey"
        cases.append(mixed)
        for frame in cases:
            with self.subTest(rows=len(frame)):
                with self.assertRaises(ValueError):
                    load_training_data(self.altered_csv(frame), allow_synthetic=True)

    def test_split_has_exact_ratios_disjoint_users_and_is_reproducible(self):
        splits = split_by_user(self.frame)
        expected = {"train": (84, 1008), "validation": (18, 216), "test": (18, 216)}
        groups = {}
        for name, part in splits.items():
            self.assertEqual((part["user_id"].nunique(), len(part)), expected[name])
            groups[name] = set(part["user_id"])
            pd.testing.assert_frame_equal(part, split_by_user(self.frame)[name])
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertEqual(sum(len(part) for part in splits.values()), len(self.frame))

    def test_feature_allowlist_excludes_all_label_and_id_fields(self):
        features = model_inputs(self.frame)
        self.assertEqual(tuple(features.columns), MODEL_FEATURES)
        self.assertFalse(
            {
                "rating",
                "relevance",
                "user_id",
                "destination_id",
                "preferred_destination",
                "label_source",
                "data_source",
                "destination_name",
            }
            & set(features.columns)
        )

    def test_imputation_scaling_and_encoding_fit_on_training_only(self):
        splits = split_by_user(self.frame)
        inputs = model_inputs(splits["train"])
        inputs.loc[0, "budget_match"] = np.nan
        inputs.loc[1, "category"] = np.nan
        encoder = make_preprocessor().fit(inputs)
        numeric_imputer = encoder.named_transformers_["numeric"].named_steps["imputer"]
        self.assertAlmostEqual(
            numeric_imputer.statistics_[0], inputs["budget_match"].median()
        )
        stats = numeric_imputer.statistics_.copy()
        unseen = model_inputs(splits["test"].iloc[:2])
        unseen["category"] = "previously unseen category"
        unseen.loc[unseen.index[0], "budget_match"] = np.nan
        transformed = encoder.transform(unseen)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_array_equal(stats, numeric_imputer.statistics_)
        self.assertNotIn(
            "previously unseen category",
            encoder.named_transformers_["categorical"]
            .named_steps["onehot"]
            .categories_[5],
        )

    def test_all_missing_numeric_column_has_stable_output_width(self):
        inputs = model_inputs(self.frame.iloc[:20])
        inputs["activity_match"] = np.nan
        encoder = make_preprocessor().fit(inputs)
        transformed = encoder.transform(inputs)
        self.assertEqual(transformed.shape[1], len(encoder.get_feature_names_out()))
        self.assertTrue(np.isfinite(transformed).all())

    def test_invalid_numbers_are_not_silently_imputed(self):
        for value in (float("inf"), -0.1, 1.1, "bad"):
            frame = self.frame.iloc[:2].copy()
            frame["budget_match"] = frame["budget_match"].astype(object)
            frame.loc[0, "budget_match"] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    model_inputs(frame)


class EvaluationAndInputTests(unittest.TestCase):
    def test_metrics_and_matrix_orientation(self):
        metrics = classification_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9])
        for name in ("accuracy", "precision", "recall", "f1_score"):
            self.assertEqual(metrics[name], 0.5)
        self.assertEqual(metrics["roc_auc"], 0.75)
        self.assertEqual(
            [
                metrics[key]
                for key in (
                    "true_negative",
                    "false_positive",
                    "false_negative",
                    "true_positive",
                )
            ],
            [1, 1, 1, 1],
        )

    def test_one_class_auc_and_invalid_scores(self):
        self.assertIsNone(classification_metrics([0, 0], [0.2, 0.3])["roc_auc"])
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [0.2, float("nan")])

    def test_friendly_example_reuses_phase_two_features(self):
        catalog = load_destinations()
        profile, _ = normalize_user_input(EXAMPLE, catalog)
        self.assertEqual(profile["budget"], 20000)
        self.assertEqual(profile["trip_duration"], 5)
        self.assertEqual(profile["travel_style"], "balanced")
        self.assertEqual(profile["travel_companion"], "solo")
        inputs, candidates = candidate_inputs(EXAMPLE, catalog)
        self.assertEqual(len(inputs), 60)
        for field, value in engineer_features(profile, candidates[0]).items():
            self.assertAlmostEqual(inputs.iloc[0][field], value)

    def test_unknown_destinations_and_conflicting_aliases_fail(self):
        catalog = load_destinations()
        for changes in (
            {"destination": "Atlantis"},
            {"trip_duration": 5},
            {"destination": "Pokhara", "destination_id": 20},
            {"rating": 5},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    candidate_inputs({**EXAMPLE, **changes}, catalog)

    def test_class_probability_uses_class_label(self):
        class ReversedClassifier:
            classes_ = np.array([1, 0])

            def predict_proba(self, data):
                return np.array([[0.8, 0.2]])

        np.testing.assert_allclose(
            positive_probability(ReversedClassifier(), [[1]]), [0.8]
        )


class ArtifactIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.models_dir, cls.results_dir = cls.root / "models", cls.root / "results"
        # Fast integration run; production CLI always uses the requested 24 cases.
        cls.results = train_models(
            models_dir=cls.models_dir,
            results_dir=cls.results_dir,
            allow_synthetic=True,
            parameter_grid={
                "n_estimators": [12, 24],
                "max_depth": [4, None],
                "class_weight": [None],
            },
            n_jobs=1,
            progress=None,
        )

    def test_artifact_roundtrip_matches_complete_pipeline(self):
        model, encoder, metadata = load_artifacts(self.models_dir)
        inputs, _ = candidate_inputs(EXAMPLE, load_destinations())
        separate = positive_probability(
            model.named_steps["classifier"], encoder.transform(inputs)
        )
        complete = positive_probability(model, inputs)
        np.testing.assert_allclose(separate, complete)
        self.assertEqual(metadata["final_model"], "random_forest")
        self.assertFalse(metadata["refit_on_validation"])
        self.assertEqual(metadata["splits"]["train"]["rows"], 1008)

    def test_saved_preprocessor_was_fitted_on_training_rows(self):
        frame, _ = load_training_data(allow_synthetic=True)
        train = split_by_user(frame)["train"]
        _, encoder, _ = load_artifacts(self.models_dir)
        statistics = (
            encoder.named_transformers_["numeric"].named_steps["imputer"].statistics_
        )
        np.testing.assert_allclose(
            statistics, model_inputs(train)[list(NUMERIC_FEATURES)].median().to_numpy()
        )

    def test_deployment_only_requires_forest_encoder_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in ("random_forest.pkl", "encoder.pkl", "model_metadata.json"):
                shutil.copy2(self.models_dir / name, directory / name)
            expected = predict_destination(EXAMPLE, models_dir=self.models_dir)
            self.assertEqual(
                predict_destination(EXAMPLE, models_dir=directory), expected
            )

    def test_prediction_returns_a_real_score_for_explicit_or_best_destination(self):
        best = predict_destination(EXAMPLE, models_dir=self.models_dir)
        explicit = predict_destination(
            {**EXAMPLE, "destination": "Pokhara"}, models_dir=self.models_dir
        )
        self.assertEqual(explicit["destination"], "Pokhara Lakeside")
        for prediction in (best, explicit):
            self.assertEqual(set(prediction), {"destination", "match_score"})
            self.assertTrue(0 <= prediction["match_score"] <= 1)
        self.assertGreaterEqual(best["match_score"], explicit["match_score"])

    def test_exports_contain_both_models_splits_and_confusion_matrices(self):
        self.assertEqual(
            set(self.results["model"]), {"random_forest", "logistic_regression"}
        )
        self.assertEqual(set(self.results["split"]), {"validation", "test"})
        self.assertEqual(len(self.results), 4)
        for row in self.results.to_dict("records"):
            total = sum(
                row[name]
                for name in (
                    "true_negative",
                    "false_positive",
                    "false_negative",
                    "true_positive",
                )
            )
            self.assertEqual(total, row["samples"])
            path = (
                self.results_dir / f"{row['model']}_{row['split']}_confusion_matrix.png"
            )
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
        tuning = pd.read_csv(self.results_dir / "random_forest_tuning.csv")
        self.assertEqual(tuning["selected"].sum(), 1)
        selected = tuning.loc[tuning["selected"]].iloc[0]
        self.assertEqual(
            selected["validation_roc_auc"], tuning["validation_roc_auc"].max()
        )

    def test_tampered_artifacts_are_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for source in self.models_dir.iterdir():
                if source.is_file():
                    shutil.copy2(source, directory / source.name)
            with (directory / "encoder.pkl").open("ab") as artifact:
                artifact.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "mismatched artifact"):
                load_artifacts(directory)

    def test_requested_full_search_has_twenty_four_combinations(self):
        from sklearn.model_selection import ParameterGrid

        self.assertEqual(len(list(ParameterGrid(RF_PARAMETER_GRID))), 24)
        self.assertEqual(RF_PARAMETER_GRID["n_estimators"], [100, 200, 500])
        self.assertEqual(RF_PARAMETER_GRID["max_depth"], [None, 8, 12, 20])
        self.assertEqual(RF_PARAMETER_GRID["class_weight"], [None, "balanced"])


if __name__ == "__main__":
    unittest.main()
