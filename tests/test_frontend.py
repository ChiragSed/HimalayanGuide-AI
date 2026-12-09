"""Product navigation, guided planning, real model output, and persistence."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from streamlit.testing.v1 import AppTest

from app.planning import DEFAULT_DRAFT, filter_destinations, planner_preferences
from app.services import DEFAULT_PREFERENCES, build_journeys, journey_markdown
from database.journeys import list_journeys, save_journey

ROOT = Path(__file__).resolve().parents[1]
NAVIGATION = [
    "Home",
    "Discover",
    "Plan My Journey",
    "Assistant",
    "Weather",
    "My Journey",
]


def planner(*, final_step=False):
    app = (
        AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
        .run()
        .switch_page("pages/plan.py")
        .run()
    )
    if final_step:
        for _ in range(6):
            app.button(key="planner_continue").click().run()
    return app


class FrontendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "src.weather.weather_api._DEFAULT_CLIENT._request",
                side_effect=TimeoutError("Offline test"),
            )
        )

    def test_home_and_navigation(self):
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertIsNotNone(app.button(key="start_planning"))
        self.assertEqual(
            [link.proto.label for link in app.get("page_link")], NAVIGATION
        )
        self.assertFalse(app.chat_input)
        self.assertTrue(any("Discover Nepal" in node.value for node in app.markdown))

    def test_discovery_filters_catalog_without_loading_model(self):
        with patch(
            "app.services.recommendation_engine",
            side_effect=AssertionError("Browse must not rank"),
        ):
            app = (
                AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
                .run()
                .switch_page("pages/discover.py")
                .run()
            )
            app.selectbox(key="browse_filter_category").set_value("Wildlife").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Chitwan" in node.value for node in app.markdown))
            self.assertFalse(
                any("Preference Match" in node.value for node in app.markdown)
            )
            app.text_input(key="browse_search").set_value("not-a-destination").run()
            self.assertTrue(any("No places match" in node.value for node in app.info))

    def test_seven_steps_and_real_top_five(self):
        app = planner(final_step=True)
        app.button(key="find_journey").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        journeys = app.session_state["journeys"]
        self.assertEqual(len(journeys), 5)
        for item in journeys:
            self.assertEqual(
                item["itinerary"]["destination"], item["recommendation"]["destination"]
            )
            self.assertEqual(len(item["itinerary"]["days"]), 5)
            budget = item["budget"]
            self.assertEqual(
                budget["total"],
                sum(
                    budget[key]
                    for key in ("transportation", "accommodation", "food", "activities")
                ),
            )
        identifier = journeys[1]["destination"]["destination_id"]
        with patch(
            "app.services.build_journeys",
            side_effect=AssertionError("Do not rank again"),
        ):
            app.button(key=f"view_{identifier}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["selected_destination"], identifier)
        self.assertTrue(app.get("download_button"))
        self.assertTrue(app.get("component_instance"))

    def test_draft_survives_back_and_page_navigation(self):
        app = planner()
        app.radio(key="plan_style").set_value("Family").run()
        app.button(key="planner_continue").click().run()
        app.number_input(key="plan_duration").set_value(7).run()
        app.button(key="planner_back").click().run()
        self.assertEqual(app.radio(key="plan_style").value, "Family")
        app.switch_page("pages/discover.py").run()
        app.switch_page("pages/plan.py").run()
        app.button(key="planner_continue").click().run()
        self.assertEqual(app.number_input(key="plan_duration").value, 7)

    def test_interest_required_and_recovers(self):
        app = planner()
        for _ in range(4):
            app.button(key="planner_continue").click().run()
        app.multiselect(key="plan_interests").set_value([]).run()
        self.assertTrue(app.button(key="planner_continue").disabled)
        app.multiselect(key="plan_interests").set_value(["Nature"]).run()
        self.assertFalse(app.button(key="planner_continue").disabled)

    def test_no_matches_and_missing_model_are_friendly(self):
        app = planner(final_step=True)
        with patch("app.services.build_journeys", return_value=[]):
            app.button(key="find_journey").click().run()
        self.assertTrue(any("No destinations match" in node.value for node in app.info))
        app.button(key="refine_plan").click().run()
        for _ in range(6):
            app.button(key="planner_continue").click().run()
        with patch(
            "app.services.build_journeys", side_effect=FileNotFoundError("private path")
        ):
            app.button(key="find_journey").click().run()
        self.assertFalse(app.exception)
        self.assertIn("couldn’t be loaded", app.error[0].value)
        self.assertNotIn("private path", app.error[0].value)
        self.assertNotIn("journeys", app.session_state.filtered_state)

    def test_saved_journey_survives_new_app_session_and_is_owner_scoped(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "journeys.db"
            original_save = save_journey
            original_list = list_journeys
            with patch(
                "app.components.destination.save_journey",
                side_effect=lambda owner, j, p, **kw: original_save(
                    owner, j, p, db_path=db, **kw
                ),
            ), patch(
                "database.journeys.list_journeys",
                side_effect=lambda owner: original_list(owner, db_path=db),
            ):
                app = planner(final_step=True)
                app.button(key="find_journey").click().run()
                identifier = app.session_state["journeys"][0]["destination"][
                    "destination_id"
                ]
                app.button(key=f"view_{identifier}").click().run()
                app.switch_page("pages/destination.py").run()
                app.session_state["map_preferences"] = {
                    "context": (identifier, 10),
                    "destination_id": identifier,
                    "radius": 10,
                    "stops": [],
                    "use_stay": False,
                    "name": "My stay",
                    "latitude": None,
                    "longitude": None,
                }
                app.button(key="detail_save").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(app.success)
                owner = app.session_state["journey_owner"]
                self.assertEqual(len(original_list(owner, db_path=db)), 1)
                app.button(key="detail_save").click().run()
                self.assertEqual(len(original_list(owner, db_path=db)), 1)
                second = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=60)
                second.query_params["journeys"] = owner
                second.run().switch_page("pages/journey.py").run()
                self.assertFalse(second.exception)
                self.assertTrue(
                    any(
                        "current trip" in node.value.lower()
                        for node in second.subheader
                    )
                )
                self.assertEqual(original_list(str(uuid4()), db_path=db), [])
                saved_id = original_list(owner, db_path=db)[0]["journey_id"]
                second.button(key=f"saved_view_{saved_id}").click().run()
                second.switch_page("pages/destination.py").run()
                second.button(key="detail_route").click().run()
                self.assertFalse(second.exception)
                self.assertEqual(second.select_slider(key="map_radius").value, 10)
                self.assertEqual(second.multiselect(key="map_stop_ids").value, [])

    def test_itemized_cost_overrides_coarse_affordability_claim(self):
        journeys = build_journeys(DEFAULT_PREFERENCES)
        above = [j for j in journeys if j["over_budget"] > 0]
        self.assertTrue(above)
        for journey in above:
            self.assertFalse(
                any(
                    "fits your budget" in reason.lower()
                    for reason in journey["recommendation"]["reasons"]
                )
            )
        text = journey_markdown(journeys[0])
        self.assertIn("## Day 5", text)
        self.assertIn("## Estimated budget", text)

    def test_style_month_group_and_fitness_adaptation(self):
        draft = deepcopy(DEFAULT_DRAFT)
        draft.update(
            style="Spiritual",
            companion="Group",
            activity="Easy",
            timing="Month",
            month="January",
        )
        request = planner_preferences(draft)
        self.assertEqual(request["season"], "winter")
        self.assertEqual(request["travel_style"], "relaxed")
        self.assertIn("Religious", request["interests"])
        self.assertEqual(request["max_difficulty"], "easy")
        self.assertEqual(request["travel_companion"], "friends")
        journeys = build_journeys(request)
        self.assertTrue(all(j["destination"]["difficulty"] == "easy" for j in journeys))

    def test_catalog_filters_require_all_constraints(self):
        rows = [
            dict(
                name="Lake",
                description="Quiet",
                category="Nature",
                region="Gandaki",
                cost_level="low",
                difficulty="easy",
                best_season="spring;autumn",
                recommended_days=2,
            )
        ]
        self.assertEqual(
            filter_destinations(rows, category="Nature", season="autumn", duration=2),
            rows,
        )
        self.assertEqual(filter_destinations(rows, season="summer"), [])
        self.assertEqual(filter_destinations(rows, duration=1), [])

    def test_local_transport_choice_reaches_calculator(self):
        access = build_journeys(DEFAULT_PREFERENCES)[1]["budget"]
        local = build_journeys(DEFAULT_PREFERENCES, include_access_transport=False)[1][
            "budget"
        ]
        self.assertLess(local["transportation"], access["transportation"])


if __name__ == "__main__":
    unittest.main()
