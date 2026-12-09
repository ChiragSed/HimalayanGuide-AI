"""Phase 4 traveler scenarios, constraint boundaries, and real-model inference."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src.machine_learning.model_utils import positive_probability
from src.machine_learning.predict import candidate_inputs
from src.preprocessing.preprocess import PROFILE_COLUMNS
from src.recommendation.explanation import generate_explanations
from src.recommendation.ranking import (
    calculate_final_score,
    destination_matching_score,
    matched_interests,
    preference_compatibility,
    rank_destinations,
)
from src.recommendation.recommender import RecommendationEngine, passes_constraints

ADVENTURE = {
    "budget": "medium",
    "duration": 5,
    "travel_style": "adventure",
    "interests": ["trekking", "photography"],
    "fitness_level": "moderate",
    "travel_companion": "friends",
    "season": "autumn",
}
FAMILY = {
    "budget": "medium",
    "duration": 5,
    "travel_style": "family",
    "interests": ["family", "wildlife"],
    "fitness_level": "low",
    "travel_companion": "family",
    "season": "autumn",
}
TREKKING = {
    "budget": "high",
    "duration": 16,
    "travel_style": "trekking",
    "interests": ["trekking"],
    "fitness_level": "high",
    "travel_companion": "friends",
    "season": "autumn",
}
BUDGET = {
    "budget": "low",
    "duration": 5,
    "travel_style": "balanced",
    "interests": ["culture", "nature"],
    "fitness_level": "moderate",
    "travel_companion": "solo",
    "season": "autumn",
}
SHORT_TRIP = {
    "budget": "medium",
    "duration": 1,
    "travel_style": "relaxed",
    "interests": ["family", "photography"],
    "fitness_level": "low",
    "travel_companion": "couple",
    "season": "autumn",
}


class RankingTests(unittest.TestCase):
    def test_weighted_sum_and_positive_compatibility_contributions(self):
        self.assertAlmostEqual(calculate_final_score(0.8, 0.5, 1), 0.78)
        self.assertEqual(calculate_final_score(0, 0, 0), 0)
        self.assertEqual(calculate_final_score(1, 1, 1), 1)
        for components in ((0.9, 0.5, 0.5), (0.5, 0.9, 0.5), (0.5, 0.5, 0.9)):
            self.assertGreater(
                calculate_final_score(*components), calculate_final_score(0.5, 0.5, 0.5)
            )

    def test_invalid_component_scores_are_rejected(self):
        for value in (-0.01, 1.01, float("nan"), float("inf"), "0.5", None, True):
            for position in range(3):
                components = [0.5, 0.5, 0.5]
                components[position] = value
                with (
                    self.subTest(value=value, position=position),
                    self.assertRaises(ValueError),
                ):
                    calculate_final_score(*components)

    def test_ranking_uses_unrounded_scores_then_stable_ids_without_mutation(self):
        def prediction(destination_id, probability):
            return {
                "destination_id": destination_id,
                "ml_score": probability,
                "preference_compatibility": 0.5,
                "destination_match": 1.0,
            }

        predictions = [
            prediction(1, 0.80001),
            prediction(3, 0.80002),
            prediction(2, 0.80002),
        ]
        original = copy.deepcopy(predictions)
        ranked = rank_destinations(predictions, top_k=10)
        self.assertEqual([row["destination_id"] for row in ranked], [2, 3, 1])
        self.assertEqual(len({round(row["final_score"] * 100, 2) for row in ranked}), 1)
        self.assertEqual(predictions, original)
        self.assertEqual(len(rank_destinations(predictions, 1)), 1)

    def test_invalid_top_k_and_empty_predictions(self):
        self.assertEqual(rank_destinations([], 5), [])
        for value in (0, -1, True, 1.5, "5", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "top_k"):
                rank_destinations([], value)

    def test_destination_score_uses_all_five_matching_features(self):
        self.assertAlmostEqual(
            destination_matching_score(
                {
                    "budget_match": 1,
                    "duration_match": 1,
                    "fitness_match": 1,
                    "season_match": 1,
                    "difficulty_match": 0.5,
                }
            ),
            0.9,
        )

    def test_activity_specific_evidence_is_not_broadened_to_inferred_category(self):
        profile = {
            "requested_interests": ("Trekking", "photography"),
            "interests": "Nature;Trekking",
        }
        destination = {"category": "Nature", "activities": "photography;lake walk"}
        self.assertEqual(
            matched_interests(profile, destination), {"photography": ["photography"]}
        )
        self.assertEqual(preference_compatibility(profile, destination), 0.5)
        destination["activities"] = "lake walk"
        self.assertEqual(preference_compatibility(profile, destination), 0)
        destination["category"] = "Trekking"
        self.assertEqual(matched_interests(profile, destination), {"Trekking": []})


class RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the completed Phase 3 artifacts, without retraining or writes.
        cls.engine = RecommendationEngine()
        cls.by_name = {row["name"]: row for row in cls.engine.destinations}

    def assert_recommendations(self, user_input, top_k=5):
        results = self.engine.recommend(user_input, top_k)
        self.assertEqual(len(results), top_k)
        self.assertEqual(len({row["destination"] for row in results}), len(results))
        self.assertEqual(
            [row["match_score"] for row in results],
            sorted((row["match_score"] for row in results), reverse=True),
        )
        profile = self.engine.process_user_input(user_input)
        for row in results:
            destination = self.by_name[row["destination"]]
            self.assertTrue(passes_constraints(profile, destination))
            self.assertEqual(row["category"], destination["category"])
            self.assertTrue(0 <= row["match_score"] <= 100)
            self.assertGreaterEqual(len(row["reasons"]), 4)
            self.assertTrue(
                all(isinstance(reason, str) and reason for reason in row["reasons"])
            )
        json.dumps(results, allow_nan=False)
        return results

    def test_adventure_traveler(self):
        results = self.assert_recommendations(ADVENTURE)
        self.assertIn("Adventure", {row["category"] for row in results})
        self.assertTrue(
            any("photography" in reason for row in results for reason in row["reasons"])
        )

    def test_family_traveler(self):
        results = self.assert_recommendations(FAMILY)
        self.assertIn("Family", {row["category"] for row in results})
        self.assertTrue(
            all(
                self.by_name[row["destination"]]["difficulty"] == "easy"
                for row in results
            )
        )

    def test_trekking_traveler(self):
        results = self.assert_recommendations(TREKKING)
        self.assertIn("Trekking", {row["category"] for row in results})
        names = {
            row["destination"] for row in self.engine.predict_destinations(TREKKING)
        }
        self.assertIn("Everest Base Camp", names)

    def test_budget_traveler(self):
        results = self.assert_recommendations(BUDGET)
        self.assertTrue(
            all(
                self.by_name[row["destination"]]["cost_level"] == "low"
                for row in results
            )
        )

    def test_short_trip_traveler(self):
        results = self.assert_recommendations(SHORT_TRIP)
        self.assertTrue(
            all(
                self.by_name[row["destination"]]["recommended_days"] == 1
                for row in results
            )
        )

    def test_low_fitness_excludes_base_camp_and_keeps_easy_destinations(self):
        preferences = {
            **TREKKING,
            "fitness_level": "low",
            "max_difficulty": "challenging",
        }
        rows = self.engine.predict_destinations(preferences)
        names = {row["destination"] for row in rows}
        self.assertNotIn("Everest Base Camp", names)
        self.assertTrue({"Phewa Lake", "Chitwan National Park", "Lumbini"} <= names)
        self.assertTrue(
            all(self.by_name[name]["difficulty"] == "easy" for name in names)
        )

    def test_constraints_are_independent_and_boundaries_inclusive(self):
        profile = self.engine.process_user_input(ADVENTURE)
        candidate = {**self.by_name["Ghorepani and Poon Hill"], "recommended_days": 5}
        self.assertTrue(passes_constraints(profile, candidate))
        for change in (
            {"cost_level": "high"},
            {"recommended_days": 6},
            {"difficulty": "challenging"},
            {"best_season": "winter"},
        ):
            with self.subTest(change=change):
                self.assertFalse(passes_constraints(profile, {**candidate, **change}))
        self.assertFalse(passes_constraints({**profile, "budget": 19999.99}, candidate))
        self.assertFalse(
            passes_constraints(
                {**profile, "max_difficulty": "easy", "fitness_level": "high"},
                candidate,
            )
        )

    def test_explicit_difficulty_limit_tightens_high_fitness(self):
        rows = self.engine.predict_destinations({**TREKKING, "difficulty": "easy"})
        self.assertTrue(rows)
        self.assertTrue(
            all(
                self.by_name[row["destination"]]["difficulty"] == "easy" for row in rows
            )
        )

    def test_no_matches_skips_inference_and_never_relaxes_constraints(self):
        with patch.object(
            self.engine.encoder,
            "transform",
            side_effect=AssertionError("No inference expected"),
        ):
            self.assertEqual(self.engine.recommend({**ADVENTURE, "budget": 0}), [])
            self.assertEqual(
                self.engine.recommend({**SHORT_TRIP, "season": "summer"}), []
            )

    def test_k_larger_than_eligible_catalog_returns_only_available_results(self):
        candidates = self.engine.predict_destinations(SHORT_TRIP)
        results = self.engine.recommend(SHORT_TRIP, top_k=100)
        self.assertEqual(len(results), len(candidates))
        self.assertLess(len(results), 100)

    def test_friendly_input_adapts_to_training_categories_and_keeps_requested_activities(
        self,
    ):
        profile = self.engine.process_user_input(ADVENTURE)
        self.assertEqual(profile["travel_style"], "active")
        self.assertEqual(profile["interests"], "Adventure;Nature;Trekking")
        self.assertEqual(
            profile["requested_interests"], ("Adventure", "Trekking", "photography")
        )
        self.assertEqual(profile["budget"], 20000)
        self.assertEqual(profile["trip_duration"], 5)
        self.assertEqual(profile["travel_companion"], "friends")
        alternate = {
            "budget": "NPR 20,000",
            "duration": "5 days",
            "interest": " Photography, TREKKING,photography ",
            "fitness": "medium",
            "season": "fall",
            "travel_style": " Adventure ",
            "companion": "friends",
        }
        self.assertEqual(profile, self.engine.process_user_input(alternate))

    def test_defaults_and_canonical_input_fields(self):
        profile = self.engine.process_user_input(
            {
                "budget": 20000,
                "trip_duration": 5,
                "interests": "Nature",
                "fitness_level": "moderate",
                "preferred_season": "autumn",
            }
        )
        self.assertEqual(profile["travel_style"], "balanced")
        self.assertEqual(profile["travel_companion"], "solo")
        self.assertIsNone(profile["age"])

    def test_invalid_inputs_and_conflicting_aliases_fail(self):
        cases = [
            None,
            [],
            {1: "invalid"},
            {key: value for key, value in ADVENTURE.items() if key != "budget"},
        ]
        cases.extend(
            {**ADVENTURE, **change}
            for change in (
                {"rating": 5},
                {"trip_duration": 5},
                {"duration": 0},
                {"duration": 1.5},
                {"budget": float("nan")},
                {"budget": -1},
                {"budget": []},
                {"budget": True},
                {"fitness_level": "superhuman"},
                {"season": "rainy"},
                {"interests": []},
                {"interests": "unknown activity"},
                {"interests": None},
                {"interests": ["nature", 5]},
                {"interests": [""]},
                {"travel_companion": ["friends"]},
                {"max_difficulty": "hard"},
                {"max_difficulty": None},
                {"max_difficulty": "easy", "difficulty": "easy"},
            )
        )
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.engine.process_user_input(value)

    def test_recommend_validates_k_before_inference(self):
        with patch.object(
            self.engine,
            "predict_destinations",
            side_effect=AssertionError("No inference expected"),
        ):
            for value in (0, -1, True, 1.5, "5"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    self.engine.recommend(ADVENTURE, value)

    def test_batched_predictions_match_the_complete_phase_three_pipeline(self):
        profile = self.engine.process_user_input(ADVENTURE)
        model_profile = {key: profile[key] for key in PROFILE_COLUMNS}
        inputs, catalog = candidate_inputs(model_profile, self.engine.destinations)
        expected = dict(
            zip(
                (row["destination_id"] for row in catalog),
                positive_probability(self.engine.model, inputs),
            )
        )
        with patch.object(
            self.engine.encoder, "transform", wraps=self.engine.encoder.transform
        ) as transform:
            predictions = self.engine.predict_destinations(ADVENTURE)
            transform.assert_called_once()
            self.assertEqual(len(transform.call_args.args[0]), len(predictions))
        np.testing.assert_allclose(
            [row["ml_score"] for row in predictions],
            [expected[row["destination_id"]] for row in predictions],
        )

    def test_request_isolation_and_reused_artifacts(self):
        user_input = copy.deepcopy(ADVENTURE)
        catalog = copy.deepcopy(self.engine.destinations)
        with patch(
            "src.recommendation.recommender.load_artifacts",
            side_effect=AssertionError("Artifacts must be reused"),
        ):
            before = self.engine.recommend(user_input)
            self.engine.recommend(FAMILY)
            after = self.engine.recommend(user_input)
        self.assertEqual(before, after)
        self.assertEqual(user_input, ADVENTURE)
        self.assertEqual(self.engine.destinations, catalog)

    def test_recommendations_use_the_documented_weighted_percentage(self):
        predictions = self.engine.predict_destinations(ADVENTURE)
        expected = sorted(
            (
                calculate_final_score(
                    row["ml_score"],
                    row["preference_compatibility"],
                    row["destination_match"],
                )
                for row in predictions
            ),
            reverse=True,
        )[:5]
        actual = self.engine.recommend(ADVENTURE)
        self.assertEqual(
            [row["match_score"] for row in actual],
            [round(100 * score, 2) for score in expected],
        )

    def test_explanations_do_not_invent_interest_or_constraint_matches(self):
        profile = self.engine.process_user_input(
            {**ADVENTURE, "travel_style": "balanced", "interests": ["photography"]}
        )
        destination = self.by_name["Ghorepani and Poon Hill"]
        reasons = generate_explanations(profile, destination)
        self.assertFalse(
            any(
                "photography" in reason or "nature interest" in reason
                for reason in reasons
            )
        )
        self.assertTrue(any("recommends 5 days" in reason for reason in reasons))
        unsupported = {
            **destination,
            "recommended_days": 6,
            "cost_level": "high",
            "best_season": "winter",
            "difficulty": "challenging",
        }
        self.assertEqual(generate_explanations(profile, unsupported), [])

    def test_missing_models_and_catalog_raise_actionable_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "train_model"):
                RecommendationEngine(models_dir=directory)
            with self.assertRaises(FileNotFoundError):
                RecommendationEngine(destinations_path=f"{directory}/missing.csv")


if __name__ == "__main__":
    unittest.main()
