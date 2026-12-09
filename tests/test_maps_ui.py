"""Streamlit route controls and Discover handoff with real maps and a temporary DB."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

from database.database import initialize_database
from src.maps import MapDataError, MapService, RouteGeometry
from src.maps.providers import ROAD_ROUTING_UNAVAILABLE

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


class MapsUITests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        path = Path(directory) / "maps.db"
        initialize_database(path)
        self.db = path
        self.service = MapService(path)
        self.enterContext(patch("app.services.map_service", return_value=self.service))
        self.enterContext(
            patch(
                "src.weather.weather_api._DEFAULT_CLIENT._request",
                side_effect=TimeoutError("Offline test"),
            )
        )

    def page(self):
        return (
            AppTest.from_file(str(APP), default_timeout=60)
            .run()
            .switch_page("pages/maps.py")
            .run()
        )

    def test_default_destination_and_interactive_component(self):
        app = self.page()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="map_destination").value, 20)
        self.assertEqual(app.multiselect(key="map_stop_ids").value, [21, 23, 24])
        self.assertTrue(app.get("component_instance"))
        content = "\n".join(node.value for node in app.markdown)
        self.assertIn("Your travel route", content)
        self.assertIn("Phewa Lake", content)
        self.assertIn(
            "28.20960, 83.95950", "\n".join(node.value for node in app.caption)
        )
        self.assertTrue(
            any(ROAD_ROUTING_UNAVAILABLE in node.value for node in app.info)
        )
        captions = "\n".join(node.value for node in app.caption)
        self.assertIn("Straight-line distance between stops:", captions)
        self.assertNotIn("Driving distance:", captions)

    def test_successful_road_route_metrics_and_trekking_access_notice(self):
        class RoadProvider:
            profile = "driving-car"

            def route(self, points):
                path = [points[0].coordinates]
                way_points = [0]
                for first, second in zip(points, points[1:]):
                    path.append(
                        (
                            (first.latitude + second.latitude) / 2 + 0.0005,
                            (first.longitude + second.longitude) / 2,
                        )
                    )
                    path.append(second.coordinates)
                    way_points.append(len(path) - 1)
                return RouteGeometry(
                    tuple(path),
                    "HeiGIT / openrouteservice",
                    "road",
                    14,
                    45,
                    profile=self.profile,
                    way_points=tuple(way_points),
                )

        road_service = MapService(self.db, route_provider=RoadProvider())
        with patch("app.services.map_service", return_value=road_service):
            app = self.page()
        self.assertFalse(app.exception)
        captions = "\n".join(node.value for node in app.caption)
        self.assertIn("Driving distance: 14.0 km", captions)
        self.assertIn("Estimated travel time: 45 min", captions)
        route_html = next(
            node.value for node in app.markdown if 'class="map-route-list"' in node.value
        )
        self.assertLess(route_html.index("Phewa Lake"), route_html.index("Sarangkot"))
        self.assertLess(route_html.index("Sarangkot"), route_html.index("World Peace Pagoda"))
        self.assertFalse(
            any(ROAD_ROUTING_UNAVAILABLE in node.value for node in app.info)
        )

        trek_id = next(
            row["destination_id"]
            for row in self.service.destinations
            if row["name"] == "Everest Base Camp"
        )
        trek_app = self.page()
        trek_app.selectbox(key="map_destination").set_value(trek_id).run()
        self.assertFalse(trek_app.exception)
        trek_captions = "\n".join(node.value for node in trek_app.caption)
        self.assertNotIn("Driving distance:", trek_captions)
        self.assertTrue(
            any(
                "nearest road-accessible point" in node.value
                for node in trek_app.info
            )
        )

    def test_cold_direct_link_has_full_navigation(self):
        with patch.object(PagesManager, "uses_pages_directory", True):
            app = (
                AppTest.from_file(str(APP), default_timeout=60)
                .switch_page("pages/maps.py")
                .run()
            )
        self.assertFalse(app.exception)
        self.assertEqual(
            [link.proto.label for link in app.get("page_link")],
            [
                "Home",
                "Discover",
                "Plan My Journey",
                "Assistant",
                "Weather",
                "My Journey",
            ],
        )

    def test_changing_destination_resets_old_route(self):
        app = self.page()
        app.selectbox(key="map_destination").set_value(1).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["map_route_context"], (1, 25))
        self.assertFalse({21, 23, 24} & set(app.multiselect(key="map_stop_ids").value))

    def test_custom_stop_order_survives_rerun(self):
        app = self.page()
        app.multiselect(key="map_stop_ids").set_value([24, 21]).run()
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect(key="map_stop_ids").value, [24, 21])
        route = next(
            node.value
            for node in app.markdown
            if 'class="map-route-list"' in node.value
        )
        self.assertLess(route.index("World Peace Pagoda"), route.index("Phewa Lake"))

    def test_incomplete_hotel_location_and_recovery(self):
        app = self.page()
        app.checkbox(key="map_use_stay").check().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Latitude" in node.value for node in app.info))
        self.assertFalse(app.get("component_instance"))
        app.number_input(key="map_stay_lat").set_value(28.21)
        app.number_input(key="map_stay_lon").set_value(83.96)
        app.text_input(key="map_stay_name").set_value("My hotel").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.get("component_instance"))
        self.assertTrue(any("My hotel" in node.value for node in app.markdown))

    def test_route_and_hotel_survive_navigation_to_another_page(self):
        app = self.page()
        app.multiselect(key="map_stop_ids").set_value([24, 21]).run()
        app.checkbox(key="map_use_stay").check().run()
        app.number_input(key="map_stay_lat").set_value(28.21)
        app.number_input(key="map_stay_lon").set_value(83.96)
        app.text_input(key="map_stay_name").set_value("My hotel").run()
        app.switch_page("pages/discover.py").run()
        app.switch_page("pages/maps.py").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.multiselect(key="map_stop_ids").value, [24, 21])
        self.assertTrue(app.checkbox(key="map_use_stay").value)
        self.assertEqual(app.number_input(key="map_stay_lon").value, 83.96)
        self.assertEqual(app.text_input(key="map_stay_name").value, "My hotel")

    def test_no_nearby_attractions_still_shows_destination(self):
        with patch.object(self.service, "nearby_attractions", return_value=[]):
            app = self.page()
        self.assertFalse(app.exception)
        self.assertTrue(app.get("component_instance"))
        self.assertTrue(
            any("no other catalog destinations" in node.value for node in app.info)
        )

    def test_missing_database_is_readable_and_does_not_crash_app(self):
        with patch(
            "app.services.map_service",
            side_effect=MapDataError("Initialize the destination database."),
        ):
            app = self.page()
        self.assertFalse(app.exception)
        self.assertIn("Initialize", app.error[0].value)

    def test_discover_opens_selected_journey_on_map(self):
        app = (
            AppTest.from_file(str(APP), default_timeout=60)
            .run()
            .switch_page("pages/plan.py")
            .run()
        )
        for _ in range(6):
            app.button(key="planner_continue").click().run()
        app.button(key="find_journey").click().run()
        chosen = app.session_state["journeys"][0]["destination"]["destination_id"]
        app.button(key=f"view_{chosen}").click().run()
        app.switch_page("pages/destination.py").run()
        selected_id = app.session_state["selected_destination"]
        app.button(key=f"map_journey_{selected_id}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key="map_destination").value, selected_id)
        self.assertIn("journeys", app.session_state.filtered_state)


if __name__ == "__main__":
    unittest.main()
