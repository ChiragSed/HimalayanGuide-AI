"""Survey/label integrity, feature contracts, and reproducible Phase 2 exports."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from database.database import load_destinations
from src.preprocessing.features import FEATURE_COLUMNS, engineer_features
from src.preprocessing.preprocess import (
    INTERACTION_COLUMNS,
    OUTPUT_FILENAMES,
    SURVEY_COLUMNS,
    SurveyValidationError,
    build_interactions,
    preprocess_surveys,
    read_survey,
    run_pipeline,
    training_data,
)
from src.preprocessing.synthetic import generate_synthetic_survey


def response(**changes):
    row = {
        "user_id": "001",
        "age": "25",
        "budget": "NPR 30,000",
        "trip_duration": "5 days",
        "travel_style": "Active",
        "interests": "Nature, adventure",
        "fitness_level": "Medium",
        "travel_companion": "Friends",
        "preferred_season": "Fall",
        "preferred_destination": "Patan Durbar Square",
        "rating": "4",
    }
    row.update(changes)
    return row


class SurveyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_destinations()

    def clean(self, *rows):
        return preprocess_surveys(
            pd.DataFrame(rows, columns=SURVEY_COLUMNS), self.catalog
        )

    def test_normalizes_case_currency_duration_categories_and_destination(self):
        cleaned, report = self.clean(
            response(interests=" nature | ADVENTURE ;Nature ", budget="Rs. 1,20,000")
        )
        self.assertEqual(cleaned.iloc[0]["user_id"], "001")
        expected = {
            "budget": 120000.0,
            "trip_duration": 5,
            "interests": "Adventure;Nature",
            "fitness_level": "moderate",
            "preferred_season": "autumn",
            "preferred_destination": 2,
        }
        for field, value in expected.items():
            self.assertEqual(cleaned.iloc[0][field], value)
        self.assertEqual(report["duplicates_removed"], 0)

    def test_removes_only_exact_normalized_duplicates(self):
        cleaned, report = self.clean(
            response(),
            response(
                budget="30000.00",
                preferred_destination="2",
                interests="adventure;nature",
            ),
        )
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(
            report, {"input_rows": 2, "normalized_rows": 1, "duplicates_removed": 1}
        )

    def test_optional_age_destination_and_rating_remain_missing(self):
        cleaned, _ = self.clean(response(age="", preferred_destination="", rating=""))
        for field in ("age", "preferred_destination", "rating"):
            self.assertTrue(pd.isna(cleaned.iloc[0][field]))
        self.assertEqual(str(cleaned["rating"].dtype), "Int64")

    def test_multiple_destinations_for_one_profile_are_retained(self):
        cleaned, _ = self.clean(
            response(), response(preferred_destination="1", rating="2")
        )
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned["user_id"].nunique(), 1)

    def test_conflicting_profiles_and_ratings_fail(self):
        for changes in (
            {"budget": "40000"},
            {"interests": "Culture"},
            {"age": ""},
            {"rating": "5"},
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(SurveyValidationError, "conflicting"):
                    self.clean(response(), response(**changes))

    def test_unknown_missing_and_out_of_range_values_fail(self):
        invalid = {
            "user_id": ["", " "],
            "age": ["NaN", "25.5", "121", "0"],
            "budget": ["", "medium", "3,00", "-1", "inf", "30000-40000", "1e5"],
            "trip_duration": ["", "0", "91", "2.5", "a week"],
            "travel_style": ["luxury", ""],
            "interests": ["Beach", "Nature;", ""],
            "fitness_level": ["extreme", ""],
            "travel_companion": ["unknown", ""],
            "preferred_season": ["spring;autumn", ""],
            "preferred_destination": ["Pokhara", "999", "2.5", "9" * 350],
            "rating": ["0", "6", "4.5", "True"],
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(SurveyValidationError, "row 2:"):
                        self.clean(response(**{field: value}))

    def test_rating_requires_destination_and_errors_are_aggregated(self):
        with self.assertRaises(SurveyValidationError) as caught:
            self.clean(
                response(preferred_destination=""), response(user_id="002", rating="6")
            )
        self.assertEqual(len(caught.exception.errors), 2)

    def test_header_only_template_is_valid(self):
        cleaned, report = preprocess_surveys(
            pd.DataFrame(columns=SURVEY_COLUMNS), self.catalog
        )
        self.assertTrue(cleaned.empty)
        self.assertEqual(report["input_rows"], 0)

    def test_normalization_is_idempotent(self):
        cleaned, _ = self.clean(
            response(),
            response(user_id="002", age="", preferred_destination="1", rating=""),
        )
        again, _ = preprocess_surveys(cleaned, self.catalog)
        assert_frame_equal(cleaned, again)


class FeatureAndInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_destinations()

    def interactions(self, *rows, data_source="survey"):
        return build_interactions(
            pd.DataFrame(rows, columns=SURVEY_COLUMNS),
            self.catalog,
            data_source=data_source,
        )

    def test_known_feature_values(self):
        profile = {
            "budget": 10000,
            "trip_duration": 5,
            "interests": "Adventure;Nature",
            "fitness_level": "low",
            "preferred_season": "winter",
            "travel_style": "relaxed",
        }
        destination = dict(
            self.catalog[0],
            cost_level="medium",
            recommended_days=10,
            category="Nature",
            difficulty="challenging",
            activities="hiking;photography;monastery visit",
            best_season="spring;autumn",
        )
        expected = [0.5, 0.5, 1 / math.sqrt(2), 1 / 3, 0.0, 2 / 3, 0.0]
        features = engineer_features(profile, destination)
        self.assertEqual(tuple(features), FEATURE_COLUMNS)
        np.testing.assert_allclose(list(features.values()), expected)

    def test_features_ignore_rating_and_preferred_destination(self):
        first = self.interactions(response(rating="1", preferred_destination="1"))
        second = self.interactions(response(rating="5", preferred_destination="60"))
        assert_frame_equal(
            first.loc[:, FEATURE_COLUMNS], second.loc[:, FEATURE_COLUMNS]
        )

    def test_features_reject_nonfinite_values_before_clipping(self):
        clean, _ = preprocess_surveys(pd.DataFrame([response()]), self.catalog)
        profile = clean.iloc[0].to_dict()
        for field in ("budget", "trip_duration"):
            for bad in (float("nan"), float("inf"), -1):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        engineer_features(
                            dict(profile, **{field: bad}), self.catalog[0]
                        )

    def test_only_observed_rating_creates_a_label(self):
        interactions = self.interactions(response())
        self.assertEqual(len(interactions), len(self.catalog))
        self.assertEqual(interactions["rating"].notna().sum(), 1)
        self.assertEqual(
            interactions.loc[interactions["destination_id"].eq(2), "relevance"].iloc[0],
            1,
        )
        unrated = interactions.loc[interactions["destination_id"].ne(2)]
        self.assertTrue(unrated["relevance"].isna().all())
        self.assertTrue(unrated["label_source"].eq("unrated").all())

    def test_rating_threshold_and_unique_pairs_with_multiple_responses(self):
        rows = [
            response(preferred_destination=str(number), rating=str(number))
            for number in range(1, 6)
        ]
        interactions = self.interactions(*rows)
        self.assertEqual(len(interactions), 60)
        self.assertFalse(interactions.duplicated(["user_id", "destination_id"]).any())
        self.assertEqual(interactions["relevance"].dropna().tolist(), [0, 0, 0, 1, 1])

    def test_preferred_destination_without_rating_stays_unlabeled(self):
        interactions = self.interactions(response(rating=""))
        self.assertTrue(interactions["rating"].isna().all())
        self.assertTrue(interactions["relevance"].isna().all())

    def test_training_selects_features_labels_and_user_groups_only(self):
        interactions = self.interactions(
            response(), response(user_id="002", rating="2")
        )
        features, labels, groups = training_data(interactions)
        self.assertEqual(tuple(features.columns), FEATURE_COLUMNS)
        self.assertEqual(features.shape, (2, 7))
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertEqual(groups.tolist(), ["001", "002"])
        self.assertFalse(
            {
                "user_id",
                "destination_id",
                "rating",
                "relevance",
                "preferred_destination",
            }
            & set(features.columns)
        )

    def test_synthetic_data_requires_explicit_training_opt_in(self):
        interactions = self.interactions(
            response(user_id="SYN-0001"), data_source="synthetic"
        )
        with self.assertRaisesRegex(ValueError, "allow_synthetic"):
            training_data(interactions)
        self.assertEqual(len(training_data(interactions, allow_synthetic=True)[1]), 1)
        with self.assertRaisesRegex(ValueError, "SYN-"):
            self.interactions(response(user_id="SYN-0001"))

    def test_training_rejects_corrupted_labels_provenance_and_features(self):
        original = self.interactions(response())
        rated_index = original.index[original["rating"].notna()][0]
        cases = {
            "relevance": [0, None],
            "rating": [6, 4.5],
            "label_source": ["unrated", "synthetic_rating"],
            "data_source": ["unknown"],
            "budget_match": [float("inf"), -1, 1.1],
            "user_id": [None, " "],
        }
        for field, values in cases.items():
            for value in values:
                broken = original.copy()
                broken[field] = broken[field].astype(object)
                broken.at[rated_index, field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        training_data(broken)

    def test_empty_template_yields_headers_and_empty_training_frames(self):
        result = build_interactions(pd.DataFrame(columns=SURVEY_COLUMNS), self.catalog)
        self.assertEqual(tuple(result.columns), INTERACTION_COLUMNS)
        features, labels, groups = training_data(result)
        self.assertEqual(features.shape, (0, 7))
        self.assertEqual(len(labels), len(groups))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw_path = self.root / "raw.csv"
        self.output = self.root / "output"
        self.catalog = load_destinations()

    def write(self, rows):
        pd.DataFrame(rows, columns=SURVEY_COLUMNS).to_csv(
            self.raw_path, index=False, encoding="utf-8-sig"
        )

    def test_file_reader_preserves_leading_zero_ids_and_unicode(self):
        self.write([response(user_id="0007"), response(user_id="यात्री-१")])
        self.assertEqual(
            read_survey(self.raw_path)["user_id"].tolist(), ["0007", "यात्री-१"]
        )

    def test_file_reader_rejects_bad_shape_and_headers(self):
        for text in (
            "",
            "user_id,age\n001,25\n",
            ",".join(SURVEY_COLUMNS) + "\n001,25\n",
            ",".join(SURVEY_COLUMNS) + "\n" + ",".join(["x"] * 12),
        ):
            self.raw_path.write_text(text, encoding="utf-8")
            with self.subTest(text=text):
                with self.assertRaises(SurveyValidationError):
                    read_survey(self.raw_path)

    def test_export_preserves_raw_reports_counts_hashes_and_is_repeatable(self):
        self.write([response(), response(), response(user_id="002", rating="2")])
        before = self.raw_path.read_bytes()
        first = run_pipeline(self.raw_path, output_dir=self.output)
        saved = {name: (self.output / name).read_bytes() for name in OUTPUT_FILENAMES}
        second = run_pipeline(self.raw_path, output_dir=self.output)
        self.assertEqual(before, self.raw_path.read_bytes())
        self.assertEqual(
            saved,
            {name: (self.output / name).read_bytes() for name in OUTPUT_FILENAMES},
        )
        self.assertEqual(first.report, second.report)
        self.assertEqual(first.report["interaction_rows"], 120)
        self.assertEqual(first.report["rated_interactions"], 2)
        self.assertEqual(first.report["unrated_interactions"], 118)
        self.assertEqual(first.report["cleaning"]["duplicates_removed"], 1)
        report = json.loads((self.output / "preprocessing_report.json").read_text())
        for name, digest in report["output_sha256"].items():
            self.assertEqual(
                hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest
            )
        persisted = pd.read_csv(
            self.output / "user_destination_interactions.csv", dtype={"user_id": str}
        )
        self.assertEqual(persisted["relevance"].isna().sum(), 118)
        self.assertEqual(len(training_data(persisted)[1]), 2)

    def test_failed_validation_does_not_replace_existing_outputs(self):
        self.write([response()])
        run_pipeline(self.raw_path, output_dir=self.output)
        before = {name: (self.output / name).read_bytes() for name in OUTPUT_FILENAMES}
        self.write([response(rating="6")])
        with self.assertRaises(SurveyValidationError):
            run_pipeline(self.raw_path, output_dir=self.output)
        self.assertEqual(
            before,
            {name: (self.output / name).read_bytes() for name in OUTPUT_FILENAMES},
        )

    def test_inputs_cannot_be_overwritten_by_outputs(self):
        self.write([response()])
        run_pipeline(self.raw_path, output_dir=self.output)
        with self.assertRaisesRegex(ValueError, "preserve the raw survey"):
            run_pipeline(self.output / "user_preferences.csv", output_dir=self.output)

    def test_empty_template_produces_report_without_fabricating_data(self):
        self.write([])
        result = run_pipeline(self.raw_path, output_dir=self.output)
        self.assertEqual(result.report["users"], 0)
        self.assertEqual(result.report["rated_interactions"], 0)
        self.assertTrue(result.report["warnings"])
        self.assertTrue(
            pd.read_csv(self.output / "user_destination_interactions.csv").empty
        )

    def test_synthetic_generation_is_seeded_sparse_and_labelled(self):
        first = generate_synthetic_survey(
            self.catalog, users=20, ratings_per_user=6, seed=42
        )
        assert_frame_equal(
            first,
            generate_synthetic_survey(
                list(reversed(self.catalog)), users=20, ratings_per_user=6, seed=42
            ),
        )
        different = generate_synthetic_survey(
            self.catalog, users=20, ratings_per_user=6, seed=43
        )
        self.assertFalse(first.equals(different))
        self.assertTrue(first["user_id"].str.startswith("SYN-").all())
        first.to_csv(self.raw_path, index=False)
        result = run_pipeline(
            self.raw_path, output_dir=self.output, data_source="synthetic"
        )
        self.assertEqual(result.report["interaction_rows"], 1200)
        self.assertEqual(result.report["rated_interactions"], 120)
        self.assertGreater(result.report["positive_labels"], 0)
        self.assertGreater(result.report["negative_labels"], 0)
        self.assertTrue(result.interactions["data_source"].eq("synthetic").all())
        self.assertTrue(result.report["warnings"])

    def test_synthetic_generator_rejects_invalid_sizes(self):
        for changes in (
            {"users": 0},
            {"users": True},
            {"ratings_per_user": 61},
            {"ratings_per_user": 0},
            {"seed": -1},
        ):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    generate_synthetic_survey(self.catalog, **changes)


if __name__ == "__main__":
    unittest.main()
