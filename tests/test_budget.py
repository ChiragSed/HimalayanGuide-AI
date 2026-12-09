"""Budget arithmetic, cost assumptions, paid activities, and catalog coverage."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from database.database import DESTINATION_COLUMNS, load_destinations
from src.budget.calculator import COST_CATEGORIES, calculate_budget
from src.budget.rates import ACCESS_ALLOWANCES, ACCESS_GROUPS
from src.itinerary.generator import generate_itinerary
from src.travel_planning import STYLES


class BudgetTests(unittest.TestCase):
    def test_pokhara_five_day_arithmetic_and_nights(self):
        budget = calculate_budget("Pokhara", "5 days", "balanced")
        self.assertEqual(budget["currency"], "NPR")
        self.assertEqual(budget["basis"], "per_person_nepali_adult")
        self.assertEqual(budget["origin"], "Kathmandu")
        self.assertEqual(budget["nights"], 4)
        self.assertEqual(budget["accommodation"], 11000)
        self.assertEqual(budget["food"], 7000)
        self.assertEqual(budget["transportation"], 4750)
        self.assertEqual(budget["activities"], 600)
        self.assertEqual(budget["total"], 23350)
        self.assertEqual(budget["estimated_range"], {"low": 18680, "high": 30355})

    def test_day_trip_has_no_hotel_charge(self):
        budget = calculate_budget("Kathmandu", 1, "balanced")
        self.assertEqual(budget["nights"], 0)
        self.assertEqual(budget["accommodation"], 0)
        self.assertGreater(budget["food"], 0)
        self.assertGreater(budget["transportation"], 0)

    def test_comfort_levels_change_costs(self):
        budgets = [
            calculate_budget("Pokhara", 5, style)
            for style in ("budget", "balanced", "luxury")
        ]
        for key in ("accommodation", "food", "transportation", "total"):
            self.assertLess(budgets[0][key], budgets[1][key])
            self.assertLess(budgets[1][key], budgets[2][key])

    def test_only_scheduled_paid_activities_are_charged(self):
        standard = calculate_budget("Pokhara", 3, "balanced")
        adventure = calculate_budget("Pokhara", 3, "adventure")
        self.assertEqual(adventure["activities"] - standard["activities"], 600)
        self.assertTrue(
            any("boating" in item["description"] for item in adventure["line_items"])
        )
        self.assertFalse(
            any("boating" in item["description"] for item in standard["line_items"])
        )
        family = calculate_budget("Pokhara", 1, "family")
        self.assertTrue(
            any("boating" in item["description"] for item in family["line_items"])
        )

    def test_paid_activity_prices_do_not_shrink_with_budget_style(self):
        for style in ("budget", "balanced", "adventure"):
            cable = calculate_budget("Chandragiri Hills", 1, style)
            ticket = next(
                item
                for item in cable["line_items"]
                if "cable car" in item["description"]
            )
            self.assertEqual(ticket["amount_npr"], 850)
            bungy = calculate_budget("Kushma", 2, style)
            ticket = next(
                item
                for item in bungy["line_items"]
                if "bungee jumping" in item["description"]
            )
            self.assertEqual(ticket["amount_npr"], 8000)

    def test_flexible_days_do_not_repeat_paid_sessions(self):
        short = calculate_budget("Pokhara", 3, "adventure")
        extended = calculate_budget("Pokhara", 7, "adventure")
        self.assertEqual(short["activities"], extended["activities"])
        self.assertGreater(extended["accommodation"], short["accommodation"])
        self.assertGreater(extended["food"], short["food"])

    def test_destination_cost_level_affects_rooms(self):
        low = calculate_budget("Begnas Lake", 3, "balanced")
        medium = calculate_budget("Phewa Lake", 3, "balanced")
        high = calculate_budget("Pokhara", 3, "balanced")
        self.assertLess(low["accommodation"], medium["accommodation"])
        self.assertLess(medium["accommodation"], high["accommodation"])

    def test_mountain_budget_covers_guide_and_avoids_daily_taxi_charges(self):
        budget = calculate_budget("Everest Base Camp", 14, "trekking")
        guide = next(
            item
            for item in budget["line_items"]
            if "guide allowance" in item["description"]
        )
        self.assertEqual(guide["quantity"], 14)
        self.assertEqual(guide["amount_npr"], 42000)
        local = next(
            item
            for item in budget["line_items"]
            if item["description"] == "Local transport allowance"
        )
        self.assertEqual(local["amount_npr"], 0)
        self.assertEqual(budget["transportation"], 20000)
        longer = calculate_budget("Everest Base Camp", 16, "trekking")
        self.assertEqual(longer["activities"], budget["activities"])
        with self.assertRaisesRegex(ValueError, "at least 14"):
            calculate_budget("Everest Base Camp", 3, "trekking")

    def test_local_only_and_return_quote_override(self):
        default = calculate_budget("Pokhara", 5, "balanced")
        local = calculate_budget(
            "Pokhara", 5, "balanced", include_access_transport=False
        )
        self.assertEqual(default["total"] - local["total"], 3000)
        self.assertIsNone(local["origin"])
        quote = calculate_budget("Pokhara", 5, "balanced", access_transport_npr=4500.5)
        self.assertEqual(quote["total"] - local["total"], 4501)
        self.assertIsNone(quote["origin"])
        self.assertTrue(
            any("supplied return access quote" in note for note in quote["assumptions"])
        )
        zero = calculate_budget("Pokhara", 5, "balanced", access_transport_npr=0)
        self.assertEqual(local["total"], zero["total"])

    def test_invalid_options_fail(self):
        for value in (True, -1, "3000", float("nan"), float("inf"), 1e300, []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                calculate_budget("Pokhara", 3, "balanced", access_transport_npr=value)
        with self.assertRaises(ValueError):
            calculate_budget("Pokhara", 3, "balanced", include_access_transport="false")
        with self.assertRaises(ValueError):
            calculate_budget(
                "Pokhara",
                3,
                "balanced",
                include_access_transport=False,
                access_transport_npr=3000,
            )

    def test_all_catalog_destinations_have_access_allowances(self):
        catalog = load_destinations()
        self.assertEqual({row["name"] for row in catalog}, set(ACCESS_ALLOWANCES))
        names = [name for _, _, group in ACCESS_GROUPS for name in group]
        self.assertEqual(len(names), len(set(names)))

    def test_all_catalog_budgets_reconcile_for_each_style(self):
        for destination in load_destinations():
            for style in STYLES:
                with self.subTest(destination=destination["name"], style=style):
                    budget = calculate_budget(
                        destination, destination["recommended_days"], style
                    )
                    self.assertEqual(
                        budget["total"], sum(budget[key] for key in COST_CATEGORIES)
                    )
                    self.assertEqual(
                        budget["total"],
                        sum(item["amount_npr"] for item in budget["line_items"]),
                    )
                    for item in budget["line_items"]:
                        self.assertEqual(
                            item["amount_npr"], item["quantity"] * item["unit_cost_npr"]
                        )
                        self.assertGreaterEqual(item["amount_npr"], 0)
                    self.assertLessEqual(
                        budget["estimated_range"]["low"], budget["total"]
                    )
                    self.assertGreaterEqual(
                        budget["estimated_range"]["high"], budget["total"]
                    )
                    json.dumps(budget, allow_nan=False)

    def test_custom_catalog_requires_an_explicit_access_estimate(self):
        row = {
            **load_destinations()[0],
            "name": "Custom catalog destination",
            "destination_id": 999,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "destinations.csv"
            with path.open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=DESTINATION_COLUMNS)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "No Kathmandu access estimate"):
                calculate_budget(999, 1, "balanced", destinations_path=path)
            result = calculate_budget(
                999, 1, "balanced", destinations_path=path, access_transport_npr=500
            )
            self.assertEqual(result["transportation"], 850)

    def test_recommendation_result_can_feed_both_planners(self):
        recommendation = {
            "destination": "Sarangkot",
            "match_score": 84.59,
            "category": "Adventure",
            "reasons": [],
        }
        plan = generate_itinerary(recommendation, 1, "adventure")
        budget = calculate_budget(recommendation, 1, "adventure")
        self.assertEqual(plan["destination_id"], budget["destination_id"])
        self.assertEqual(plan["duration"], budget["duration"])
        self.assertEqual(plan["travel_style"], budget["travel_style"])


if __name__ == "__main__":
    unittest.main()
