"""Map geometry and route contracts using temporary SQLite catalogs, no HTTP."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import folium
import httpx

from config.settings import RoutingSettings
from database.database import get_connection, initialize_database
from src.maps import (
    HeiGITRouteProvider,
    MapDataError,
    MapService,
    RouteGeometry,
    RoutePoint,
    RoutingUnavailableError,
    create_destination_map,
)
from src.maps.map_service import distance_km
from src.maps.providers import (
    HEIGIT_DIRECTIONS_ENDPOINT,
    OutlineRouteProvider,
    ROAD_ROUTING_UNAVAILABLE,
)


class HeiGITProviderTests(unittest.TestCase):
    def setUp(self):
        self.points = (
            RoutePoint("Pokhara", 28.20, 83.90),
            RoutePoint("Phewa Lake", 28.21, 83.95),
        )
        self.payload = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [
                            [83.90, 28.20],
                            [83.925, 28.205],
                            [83.95, 28.21],
                        ],
                    },
                    "properties": {
                        "summary": {"distance": 12345.6, "duration": 2345},
                        "way_points": [0, 2],
                    },
                }
            ],
        }

    def test_posts_lon_lat_and_returns_real_route_geometry_and_metrics(self):
        client = Mock()
        client.post.return_value = httpx.Response(200, json=self.payload)
        provider = HeiGITRouteProvider(
            RoutingSettings(api_key="test-routing-key"), client=client
        )

        route = provider.route(self.points)
        request_url, = client.post.call_args.args
        request = client.post.call_args.kwargs
        self.assertEqual(
            request_url,
            f"{HEIGIT_DIRECTIONS_ENDPOINT}driving-car/geojson",
        )
        self.assertEqual(
            request["json"]["coordinates"], [[83.9, 28.2], [83.95, 28.21]]
        )
        self.assertEqual(request["headers"]["Authorization"], "test-routing-key")
        self.assertEqual(route.kind, "road")
        self.assertEqual(route.source, "HeiGIT / openrouteservice")
        self.assertEqual(route.coordinates[1], (28.205, 83.925))
        self.assertAlmostEqual(route.distance_km, 12.3456)
        self.assertAlmostEqual(route.duration_minutes, 2345 / 60)
        self.assertEqual(route.way_points, (0, 2))

    def test_successful_routes_are_cached_by_coordinates_and_profile(self):
        client = Mock()
        client.post.return_value = httpx.Response(200, json=self.payload)
        provider = HeiGITRouteProvider(
            RoutingSettings(api_key="test-routing-key"), client=client
        )

        first = provider.route(self.points)
        second = provider.route(self.points)
        provider.route(self.points, refresh=True)

        self.assertEqual(first, second)
        self.assertEqual(client.post.call_count, 2)

    def test_missing_key_invalid_coordinates_and_http_errors_fail_safely(self):
        client = Mock()
        missing_key_provider = HeiGITRouteProvider(
            RoutingSettings(api_key=""), client=client
        )
        with self.assertRaises(RoutingUnavailableError) as missing_key:
            missing_key_provider.route(self.points)
        self.assertEqual(missing_key.exception.reason_code, "missing_key")
        client.post.assert_not_called()

        provider = HeiGITRouteProvider(
            RoutingSettings(api_key="test-routing-key"), client=client
        )
        invalid = (RoutePoint("Reversed", 84, 28), self.points[1])
        with self.assertRaises(RoutingUnavailableError) as invalid_coordinates:
            provider.route(invalid)
        self.assertEqual(invalid_coordinates.exception.reason_code, "invalid_coordinates")
        client.post.assert_not_called()

        for status, reason in (
            (400, "unavailable"),
            (401, "unauthorized"),
            (403, "unauthorized"),
            (404, "no_route"),
            (429, "rate_limited"),
            (503, "unavailable"),
        ):
            with self.subTest(status=status):
                client.post.return_value = httpx.Response(status)
                with self.assertRaises(RoutingUnavailableError) as failure:
                    provider.route(self.points)
                self.assertEqual(failure.exception.reason_code, reason)
                self.assertNotIn("test-routing-key", str(failure.exception))


class MapServiceTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        self.db = Path(self.directory) / "destinations.db"
        initialize_database(self.db)
        # Keep catalog/map tests independent of a developer's local routing key.
        self.enterContext(
            patch(
                "src.maps.map_service.get_default_route_provider",
                return_value=OutlineRouteProvider(),
            )
        )
        self.service = MapService(self.db)

    def test_database_is_source_of_coordinates_and_input_cannot_override(self):
        with get_connection(self.db) as connection:
            connection.execute(
                "UPDATE Destinations SET latitude = 28.21, longitude = 83.95 WHERE destination_id = 20"
            )
        service = MapService(self.db)
        plan = service.plan_route(
            {"destination": "Pokhara", "latitude": 0, "longitude": 0}
        )
        self.assertEqual(plan["destination"]["latitude"], 28.21)
        self.assertEqual(plan["points"][0]["longitude"], 83.95)
        self.assertEqual(plan["destination"]["destination_id"], 20)

    def test_missing_database_is_not_created_or_seeded_implicitly(self):
        path = Path(self.directory) / "missing.db"
        with self.assertRaises(MapDataError):
            MapService(path)
        self.assertFalse(path.exists())

    def test_empty_and_malformed_database_report_actionable_errors(self):
        for name, schema in (("empty", True), ("invalid", False)):
            path = Path(self.directory) / f"{name}.db"
            if schema:
                initialize_database(path, csv_path=None)
            else:
                path.write_bytes(b"invalid database")
            with self.assertRaises(MapDataError):
                MapService(path)

    def test_catalog_copies_and_recommendation_resolution(self):
        records = self.service.destinations
        records[0]["name"] = "Changed"
        self.assertNotEqual(self.service.destinations[0]["name"], "Changed")
        self.assertEqual(
            self.service.resolve({"destination": "Pokhara", "match_score": 94})[
                "destination_id"
            ],
            20,
        )
        with self.assertRaises(ValueError):
            self.service.resolve({"destination": "Pokhara", "destination_id": 1})
        with self.assertRaises(ValueError):
            self.service.resolve("Unknown")

    def test_haversine_distance_and_validation(self):
        self.assertAlmostEqual(distance_km((28, 84), (29, 84)), 111.195, places=2)
        self.assertEqual(distance_km((28, 84), (28, 84)), 0)
        self.assertAlmostEqual(
            distance_km((28, 84), (29, 85)), distance_km((29, 85), (28, 84))
        )
        for value in (True, float("nan"), float("inf"), -200, "28"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                distance_km((value, 84), (29, 85))

    def test_nearby_places_use_distance_and_respect_radius_and_limit(self):
        nearby = self.service.nearby_attractions("Pokhara", radius_km=5)
        names = {row["name"] for row in nearby}
        self.assertTrue({"Phewa Lake", "Sarangkot", "World Peace Pagoda"} <= names)
        self.assertNotIn("Pokhara Lakeside", names)
        self.assertNotIn("Kathmandu Durbar Square", names)
        self.assertNotIn("Begnas Lake", names)
        self.assertTrue(all(row["distance_km"] <= 5 for row in nearby))
        self.assertEqual(
            nearby,
            sorted(nearby, key=lambda row: (row["distance_km"], row["destination_id"])),
        )
        self.assertEqual(len(self.service.nearby_attractions("Pokhara", limit=2)), 2)
        self.assertIn(
            "Begnas Lake",
            {
                r["name"]
                for r in self.service.nearby_attractions("Pokhara", radius_km=25)
            },
        )

    def test_invalid_search_parameters_rejected(self):
        for radius in (0, 101, True, float("nan"), "25"):
            with self.assertRaises(ValueError):
                self.service.nearby_attractions("Pokhara", radius_km=radius)
        for limit in (0, 61, True, 2.5):
            with self.assertRaises(ValueError):
                self.service.nearby_attractions("Pokhara", limit=limit)

    def test_pokhara_route_matches_requested_stop_order(self):
        plan = self.service.plan_route("Pokhara")
        self.assertEqual(
            [point["name"] for point in plan["points"]],
            ["Pokhara Lakeside", "Phewa Lake", "Sarangkot", "World Peace Pagoda"],
        )
        self.assertEqual(len(plan["legs"]), 3)
        self.assertGreater(plan["straight_line_total_km"], 0)
        self.assertEqual(plan["route"]["kind"], "outline")
        self.assertIsNone(plan["route"]["distance_km"])
        self.assertIsNone(plan["route"]["duration_minutes"])

    def test_custom_stay_and_stop_order_are_preserved(self):
        start = {"name": "My hotel", "latitude": 28.21, "longitude": 83.96}
        plan = self.service.plan_route("Pokhara", stop_ids=[24, 21, 23], start=start)
        self.assertEqual(plan["points"][0]["role"], "start")
        self.assertEqual(
            [p["destination_id"] for p in plan["points"]], [None, 24, 21, 23]
        )
        self.assertEqual(plan["route"]["coordinates"][0], (28.21, 83.96))
        self.assertEqual(
            self.service.plan_route("Pokhara", start=start, stop_ids=[])["points"][-1][
                "destination_id"
            ],
            20,
        )

    def test_missing_or_invalid_stay_coordinates_rejected(self):
        for start in (
            {},
            {"name": "Hotel", "latitude": None, "longitude": 84},
            {"name": "Hotel", "latitude": 28, "longitude": True},
            {"name": " ", "latitude": 28, "longitude": 84},
            {"name": "Hotel", "latitude": 28, "longitude": 120},
        ):
            with self.assertRaises(ValueError):
                self.service.plan_route("Pokhara", start=start)

    def test_invalid_duplicate_or_out_of_radius_stops_rejected(self):
        for stops in ([21, 21], [999], [1], [True], ["21"], "21", [21] * 13):
            with self.subTest(stops=stops), self.assertRaises(ValueError):
                self.service.plan_route("Pokhara", stop_ids=stops)

    def test_single_destination_and_remote_trek_do_not_invent_route_stages(self):
        plan = self.service.plan_route("Pokhara", stop_ids=[])
        self.assertEqual(len(plan["points"]), 1)
        self.assertEqual(plan["legs"], [])
        self.assertEqual(plan["straight_line_total_km"], 0)
        self.assertEqual(self.service.suggested_stops("Everest Base Camp"), [])
        self.assertIsInstance(
            self.service.create_map(self.service.plan_route("Everest Base Camp")),
            folium.Map,
        )

    def test_folium_map_contains_osm_attribution_coordinates_and_outline(self):
        html = (
            self.service.create_map(self.service.plan_route("Pokhara"))
            .get_root()
            .render()
        )
        for text in (
            "tile.openstreetmap.org/{z}/{x}/{y}.png",
            "openstreetmap.org/copyright",
            "Phewa Lake",
            "World Peace Pagoda",
            "28.20960, 83.95950",
            "L.polyline",
            "7 9",
            "Nearby places",
            "L.control.layers",
        ):
            self.assertIn(text, html)
        self.assertIsInstance(
            create_destination_map("Pokhara", db_path=self.db), folium.Map
        )

    def test_popup_and_tooltip_escape_html_and_javascript_template_text(self):
        name = "<img src=x onerror=alert(1)>`${alert(2)}\\u003cscript\\u003e"
        plan = self.service.plan_route(
            "Pokhara", start={"name": name, "latitude": 28.21, "longitude": 83.96}
        )
        html = self.service.create_map(plan).get_root().render()
        self.assertNotIn("<img src=x", html)
        self.assertNotIn("${alert(2)}", html)
        self.assertNotIn("\\u003cscript", html)
        self.assertIn("&lt;img", html)
        self.assertIn("&#96;", html)

    def test_returned_road_geometry_and_metrics_are_preserved_in_the_map(self):
        class Provider:
            profile = "driving-car"

            def route(self, points):
                self.points = points
                # Simulate a provider path with bends between the selected stops.
                path = [points[0].coordinates]
                indexes = [0]
                for first, second in zip(points, points[1:]):
                    path.append(
                        (
                            (first.latitude + second.latitude) / 2 + 0.002,
                            (first.longitude + second.longitude) / 2 + 0.001,
                        )
                    )
                    path.append(second.coordinates)
                    indexes.append(len(path) - 1)
                self.path = tuple(path)
                return RouteGeometry(
                    self.path,
                    "Test road provider",
                    "road",
                    14.0,
                    45.0,
                    profile=self.profile,
                    way_points=tuple(indexes),
                )

        provider = Provider()
        service = MapService(self.db, route_provider=provider)
        plan = service.plan_route("Pokhara")
        self.assertEqual(plan["route"]["source"], "Test road provider")
        self.assertEqual(plan["route"]["distance_km"], 14)
        self.assertEqual(plan["route"]["duration_minutes"], 45)
        self.assertEqual(plan["route"]["profile"], "driving-car")
        self.assertEqual(len(provider.points), 4)
        self.assertGreater(len(plan["route"]["coordinates"]), len(plan["points"]))
        self.assertEqual(plan["route"]["coordinates"], provider.path)
        self.assertIsNone(plan["routing_notice"])
        map_view = service.create_map(plan)
        lines = [
            child
            for layer in map_view._children.values()
            if isinstance(layer, folium.FeatureGroup)
            for child in layer._children.values()
            if isinstance(child, folium.PolyLine)
        ]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].locations, [list(point) for point in provider.path])
        self.assertNotIn(
            '"dashArray": "7 9"', map_view.get_root().render()
        )

    def test_outline_provider_cannot_claim_travel_time_and_falls_back(self):
        class InvalidProvider:
            def route(self, points):
                return RouteGeometry(
                    tuple(p.coordinates for p in points), "Invalid", duration_minutes=5
                )

        plan = MapService(self.db, route_provider=InvalidProvider()).plan_route("Pokhara")
        self.assertEqual(plan["route"]["kind"], "outline")
        self.assertEqual(plan["routing_notice"], ROAD_ROUTING_UNAVAILABLE)
        self.assertIsNone(plan["route"]["duration_minutes"])

    def test_routing_failure_retains_stops_without_exposing_credentials(self):
        provider = Mock()
        provider.profile = "driving-car"
        provider.route.side_effect = RuntimeError("Authorization: sensitive-api-key")
        service = MapService(self.db, route_provider=provider)
        plan = service.plan_route("Pokhara", stop_ids=[24, 21])
        self.assertEqual(plan["routing_notice"], ROAD_ROUTING_UNAVAILABLE)
        self.assertIn("temporarily unavailable", plan["routing_detail"])
        self.assertEqual([point["destination_id"] for point in plan["points"]], [20, 24, 21])
        self.assertEqual(plan["route"]["kind"], "outline")
        self.assertIsNone(plan["route"]["distance_km"])
        self.assertIsNone(plan["route"]["duration_minutes"])
        self.assertNotIn("sensitive-api-key", str(plan))
        self.assertIn('"dashArray": "7 9"', service.create_map(plan).get_root().render())

    def test_malformed_route_results_fall_back_without_map_errors(self):
        points = tuple(
            (point["latitude"], point["longitude"])
            for point in self.service.plan_route("Pokhara")["points"]
        )
        paths = (
            None,
            RouteGeometry((), "Malformed", "road", 10, 20),
            RouteGeometry(((28, 84), (28.1, 84.1)), "Wrong endpoints", "road", 10, 20),
            RouteGeometry(points, "Missing distance", "road", None, 20),
            RouteGeometry(points, "Missing duration", "road", 10, None),
            RouteGeometry(points, "NaN distance", "road", float("nan"), 20),
            RouteGeometry(((True, 84), *points[1:]), "Invalid latitude", "road", 10, 20),
            RouteGeometry(points, "Wrong order", "road", 10, 20, way_points=(0, 2, 1, 3)),
            RouteGeometry(points, "Missing stop", "road", 10, 20, way_points=(0, 3)),
            RouteGeometry(points, "Stop outside path", "road", 10, 20, way_points=(0, 1, 2, 99)),
            RouteGeometry(points, "Wrong stop location", "road", 10, 20, way_points=(0, 0, 2, 3)),
        )
        for geometry in paths:
            with self.subTest(geometry=geometry):
                provider = Mock()
                provider.profile = "driving-car"
                provider.route.return_value = geometry
                service = MapService(self.db, route_provider=provider)
                plan = service.plan_route("Pokhara")
                self.assertEqual(plan["route"]["kind"], "outline")
                self.assertEqual(plan["routing_notice"], ROAD_ROUTING_UNAVAILABLE)
                self.assertIsNone(plan["route"]["distance_km"])
                self.assertIsNone(plan["route"]["duration_minutes"])
                self.assertIsInstance(service.create_map(plan), folium.Map)

    def test_trekking_catalog_destinations_never_request_driving_routes(self):
        provider = Mock()
        provider.profile = "driving-car"
        service = MapService(self.db, route_provider=provider)
        start = {"name": "Traveler's starting point", "latitude": 28.21, "longitude": 83.96}
        for destination in (
            "Everest Base Camp", "Mardi Himal Trek", "Annapurna Base Camp", "Langtang Valley",
            "Gosaikunda", "Phoksundo Lake", "Rara Lake", "Khaptad National Park",
        ):
            with self.subTest(destination=destination):
                plan = service.plan_route(destination, start=start, stop_ids=[])
                self.assertEqual(plan["route"]["kind"], "outline")
                self.assertEqual(len(plan["points"]), 2)
                self.assertIsNone(plan["route"]["distance_km"])
                self.assertIsNone(plan["route"]["duration_minutes"])
                self.assertEqual(plan["routing_notice"], ROAD_ROUTING_UNAVAILABLE)
                self.assertIn("nearest road-accessible point", plan["trekking_notice"])
                self.assertIn("no road-access point", plan["routing_detail"])
                self.assertEqual(service.suggested_stops(destination), [])
                self.assertIsInstance(service.create_map(plan), folium.Map)
        provider.route.assert_not_called()

    def test_trekking_is_detected_from_catalog_metadata_after_renaming(self):
        with get_connection(self.db) as connection:
            connection.execute(
                "UPDATE Destinations SET name = 'Mountain excursion', category = 'Nature' "
                "WHERE name = 'Everest Base Camp'"
            )
        provider = Mock()
        provider.profile = "driving-car"
        plan = MapService(self.db, route_provider=provider).plan_route(
            "Mountain excursion", start={"name": "Hotel", "latitude": 28.21, "longitude": 83.96},
            stop_ids=[],
        )
        provider.route.assert_not_called()
        self.assertEqual(plan["route"]["kind"], "outline")
        self.assertIsNotNone(plan["trekking_notice"])

    def test_day_hiking_stops_keep_live_driving_routes(self):
        provider = Mock()
        provider.profile = "driving-car"
        provider.route.side_effect = lambda points: RouteGeometry(
            tuple(point.coordinates for point in points), "Test roads", "road", 12, 40,
            profile="driving-car", way_points=tuple(range(len(points))),
        )
        plan = MapService(self.db, route_provider=provider).plan_route("Pokhara", stop_ids=[23, 24])
        provider.route.assert_called_once()
        self.assertEqual(plan["route"]["kind"], "road")
        self.assertIsNone(plan["trekking_notice"])

    def test_explicit_walking_profile_can_route_a_trek_without_driving_claims(self):
        provider = Mock()
        provider.profile = "foot-walking"
        provider.route.side_effect = lambda points: RouteGeometry(
            tuple(point.coordinates for point in points), "Test walking paths", "walking", 30, 480,
            profile="foot-walking", way_points=tuple(range(len(points))),
        )
        plan = MapService(self.db, route_provider=provider).plan_route(
            "Mardi Himal Trek", stop_ids=[],
            start={"name": "Traveler's starting point", "latitude": 28.45, "longitude": 83.90},
        )
        provider.route.assert_called_once()
        self.assertEqual(plan["route"]["kind"], "walking")
        self.assertEqual(plan["route"]["profile"], "foot-walking")
        self.assertEqual(plan["route"]["duration_minutes"], 480)
        self.assertIsNotNone(plan["trekking_notice"])
        self.assertIsNone(plan["routing_notice"])

    def test_single_destination_does_not_request_meaningless_one_point_route(self):
        provider = Mock()
        provider.profile = "driving-car"
        plan = MapService(self.db, route_provider=provider).plan_route("Pokhara", stop_ids=[])
        provider.route.assert_not_called()
        self.assertEqual(plan["route"]["kind"], "outline")
        self.assertIsNone(plan["routing_notice"])

    def test_invalid_input_is_rejected_before_calling_the_provider(self):
        provider = Mock()
        provider.profile = "driving-car"
        service = MapService(self.db, route_provider=provider)
        with self.assertRaises(ValueError):
            service.plan_route("Pokhara", start={"name": "Hotel", "latitude": 84, "longitude": 28})
        with self.assertRaises(ValueError):
            service.plan_route("Pokhara", stop_ids=[999])
        provider.route.assert_not_called()


if __name__ == "__main__":
    unittest.main()
