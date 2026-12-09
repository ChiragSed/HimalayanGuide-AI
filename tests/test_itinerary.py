"""Catalog integration, travel pace, and duration behavior for Phase 5 plans."""

from __future__ import annotations

import copy
import json
import unittest

from database.database import load_destinations
from src.itinerary.generator import generate_itinerary
from src.travel_planning import STYLES, normalize_duration, prepare_trip


class ItineraryTests(unittest.TestCase):
    def test_pokhara_three_day_example(self):
        plan = generate_itinerary("Pokhara", "3 days", "balanced")
        self.assertEqual(plan["destination"], "Pokhara Lakeside")
        self.assertEqual(plan["duration"], 3)
        self.assertEqual(plan["recommended_duration"], 3)
        self.assertEqual([day["day"] for day in plan["days"]], [1, 2, 3])
        self.assertIn("Phewa Lake", plan["days"][0]["activities"][0])
        self.assertIn("World Peace Pagoda", plan["days"][0]["activities"][1])
        self.assertIn("Sarangkot sunrise", plan["days"][1]["activities"])
        self.assertTrue(
            any(
                "Food experience" in activity
                for activity in plan["days"][2]["activities"]
            )
        )
        self.assertTrue(all(len(day["activities"]) == 2 for day in plan["days"]))
        json.dumps(plan, allow_nan=False)

    def test_styles_change_pace_and_experiences(self):
        relaxed = generate_itinerary("Pokhara", 3, "relaxed")
        active = generate_itinerary("Pokhara", 3, "adventure")
        self.assertTrue(all(len(day["activities"]) == 1 for day in relaxed["days"]))
        self.assertTrue(all(len(day["activities"]) == 3 for day in active["days"]))
        self.assertIn("boating", active["days"][0]["activity_tags"])
        self.assertIn(
            "boating",
            generate_itinerary("Pokhara", 3, "family")["days"][0]["activity_tags"],
        )
        self.assertIn(
            "resort stay",
            generate_itinerary("Pokhara", 3, "luxury")["days"][0]["activity_tags"],
        )

    def test_category_and_activities_shape_catalog_plans(self):
        for destination, activity in (
            ("Chitwan", "guided safari"),
            ("Lumbini", "pilgrimage"),
            ("Kathmandu", "heritage walk"),
            ("Trishuli River at Charaudi", "rafting"),
        ):
            with self.subTest(destination=destination):
                plan = generate_itinerary(destination, 3, "balanced")
                self.assertIn(activity, plan["days"][0]["activity_tags"])
                self.assertIn(plan["category"], plan["days"][0]["title"])

    def test_recommended_duration_spreads_activities(self):
        plan = generate_itinerary("Chitwan", 3, "balanced")
        self.assertTrue(all(day["activity_tags"] for day in plan["days"]))
        self.assertEqual(
            len({tag for day in plan["days"] for tag in day["activity_tags"]}), 3
        )
        # A slower pace can use additional days instead of dropping an activity.
        extended = generate_itinerary("Lumbini", 3, "family")
        self.assertTrue(all(day["activity_tags"] for day in extended["days"]))

    def test_short_city_stay_is_a_highlights_plan(self):
        plan = generate_itinerary("Pokhara", 1, "balanced")
        self.assertEqual(len(plan["days"]), 1)
        self.assertTrue(any("highlights visit" in note for note in plan["notes"]))

    def test_long_stay_has_explicit_flexible_days(self):
        plan = generate_itinerary("Pokhara", 7, "balanced")
        self.assertEqual(len(plan["days"]), 7)
        self.assertTrue(
            all(
                day["is_flexible"] and not day["activity_tags"]
                for day in plan["days"][3:]
            )
        )
        self.assertFalse(
            any(
                "Phewa Lake" in activity
                for day in plan["days"][3:]
                for activity in day["activities"]
            )
        )

    def test_mountain_route_cannot_be_compressed_by_style(self):
        for style in STYLES:
            with (
                self.subTest(style=style),
                self.assertRaisesRegex(ValueError, "at least 14 days"),
            ):
                generate_itinerary("Everest Base Camp", 5, style)

    def test_missing_route_data_is_explicit_and_extra_days_are_preserved(self):
        plan = generate_itinerary("Everest Base Camp", 16, "trekking")
        self.assertEqual(plan["plan_type"], "route_outline")
        self.assertEqual(len(plan["days"]), 16)
        self.assertTrue(all(not day["is_flexible"] for day in plan["days"][:14]))
        self.assertTrue(all(day["is_flexible"] for day in plan["days"][14:]))
        self.assertTrue(
            any("no verified daily route stages" in note for note in plan["notes"])
        )
        self.assertTrue(
            any(
                "mountain viewing" in activity
                for activity in plan["days"][0]["activities"]
            )
        )
        relaxed = generate_itinerary("Everest Base Camp", 16, "relaxed")
        self.assertEqual(len(relaxed["days"]), len(plan["days"]))
        self.assertEqual(len(relaxed["days"][0]["activities"]), 1)
        self.assertEqual(len(plan["days"][0]["activities"]), 3)

    def test_poon_hill_template_retains_return_leg(self):
        plan = generate_itinerary("Poon Hill", 5, "active")
        self.assertEqual(plan["plan_type"], "trek_template")
        self.assertEqual(plan["days"][-1]["title"], "Return to Nayapul")
        self.assertIn("sunrise viewing", plan["days"][2]["activity_tags"])
        with self.assertRaises(ValueError):
            generate_itinerary("Poon Hill", 4, "active")

    def test_all_catalog_entries_and_styles_produce_serializable_plans(self):
        for destination in load_destinations():
            for style in STYLES:
                with self.subTest(destination=destination["name"], style=style):
                    plan = generate_itinerary(
                        destination["destination_id"],
                        destination["recommended_days"],
                        style,
                    )
                    self.assertEqual(len(plan["days"]), destination["recommended_days"])
                    self.assertEqual(
                        [day["day"] for day in plan["days"]],
                        list(range(1, plan["duration"] + 1)),
                    )
                    self.assertTrue(all(day["activities"] for day in plan["days"]))
                    json.dumps(plan, allow_nan=False)

    def test_ids_names_and_recommendation_results_are_equivalent(self):
        expected = generate_itinerary("Pokhara", 3, "balanced")
        recommendation = {
            "destination": "Pokhara Lakeside",
            "category": "Luxury",
            "match_score": 85,
            "reasons": [],
        }
        before = copy.deepcopy(recommendation)
        self.assertEqual(expected, generate_itinerary(20, 3, "balanced"))
        self.assertEqual(expected, generate_itinerary(" POKHARA ", 3, " Standard "))
        self.assertEqual(expected, generate_itinerary(recommendation, 3, "balanced"))
        self.assertEqual(recommendation, before)
        with self.assertRaisesRegex(ValueError, "different catalog entries"):
            generate_itinerary({"destination_id": 20, "name": "Lumbini"}, 3, "balanced")

    def test_invalid_inputs_raise_value_errors(self):
        for value in (
            True,
            False,
            None,
            0,
            -1,
            91,
            2.5,
            float("nan"),
            "3.5 days",
            [],
            "three days",
        ):
            with self.subTest(duration=value), self.assertRaises(ValueError):
                normalize_duration(value)
        for destination in (
            "Atlantis",
            "",
            9999,
            True,
            [],
            {},
            {"name": None},
            {"name": {"name": "Pokhara"}},
        ):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                generate_itinerary(destination, 3, "balanced")
        for style in ("unknown", "", None, True):
            with self.subTest(style=style), self.assertRaises(ValueError):
                generate_itinerary("Pokhara", 3, style)

    def test_caller_cannot_replace_catalog_facts(self):
        request = {
            "name": "Pokhara",
            "cost_level": "low",
            "activities": "bungee jumping",
            "recommended_days": 99,
        }
        trip = prepare_trip(request, 3, "balanced")
        self.assertEqual(trip.destination["cost_level"], "high")
        self.assertEqual(trip.destination["recommended_days"], 3)
        self.assertNotIn("bungee jumping", trip.destination["activities"])


if __name__ == "__main__":
    unittest.main()
