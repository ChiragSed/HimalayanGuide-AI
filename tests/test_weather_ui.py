"""Streamlit weather and Discover integration; all provider calls are fixtures."""

from datetime import timedelta
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from streamlit.runtime.pages_manager import PagesManager
from streamlit.testing.v1 import AppTest

from app.components.weather import weather_summary_html
from app.services import DEFAULT_PREFERENCES, build_journeys, journey_markdown
from config.settings import WeatherSettings
from src.weather.weather_api import WeatherClient, utc_now
from tests.test_weather import payload

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def weather_page():
    return (
        AppTest.from_file(str(APP), default_timeout=60)
        .run()
        .switch_page("pages/weather.py")
        .run()
    )


class WeatherUITests(unittest.TestCase):
    def setUp(self):
        self.settings = self.enterContext(
            patch(
                "config.settings.WeatherSettings.load", return_value=WeatherSettings()
            )
        )
        data = payload()
        self.request = Mock(return_value=data)
        self.client = WeatherClient(
            WeatherSettings(), request_json=self.request
        )
        self.enterContext(patch("src.weather.weather_api._DEFAULT_CLIENT", self.client))

    def test_weather_is_available_without_credentials(self):
        app = weather_page()
        self.assertFalse(app.exception)
        self.assertFalse(
            app.button(key="FormSubmitter:weather_search-Check weather").disabled
        )
        self.assertFalse(app.info)
        self.assertTrue(any("https://open-meteo.com/" in node.value for node in app.markdown))
        self.request.assert_not_called()
        self.assertFalse(
            any('class="weather-temperature"' in node.value for node in app.markdown)
        )

    def test_cold_weather_link_includes_shared_navigation(self):
        with patch.object(PagesManager, "uses_pages_directory", True):
            app = (
                AppTest.from_file(str(APP), default_timeout=60)
                .switch_page("pages/weather.py")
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

    def test_check_persists_result_and_refresh_fetches_again(self):
        app = weather_page()
        app.button(key="FormSubmitter:weather_search-Check weather").click().run()
        self.assertFalse(app.exception)
        content = "\n".join(node.value for node in app.markdown)
        self.assertIn("22°C", content)
        self.assertIn("Excellent", content)
        self.assertIn("Rain chance today", content)
        self.assertIn("Clear sky", content)
        self.assertIn("Feels like", content)
        self.assertIn("Humidity", content)
        self.assertIn("Wind now", content)
        self.assertIn("Open-Meteo", content)
        self.assertIn("https://open-meteo.com/", content)
        self.assertEqual(
            [node.label for node in app.expander],
            ["Why this recommendation?", "Weather details"],
        )
        self.assertTrue(any("Comfortable temperature" in node.value for node in app.markdown))
        self.assertTrue(any("Observed" in node.value for node in app.caption))
        self.assertEqual(self.request.call_count, 1)
        app.run()
        self.assertEqual(self.request.call_count, 1)
        app.button(key="refresh_weather").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(self.request.call_count, 2)

    def test_provider_failure_and_explicit_retry(self):
        self.request.side_effect = TimeoutError("private URL")
        app = weather_page()
        app.button(key="FormSubmitter:weather_search-Check weather").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Weather data is temporarily unavailable." in node.value for node in app.info))
        self.assertFalse(any('class="weather-temperature"' in node.value for node in app.markdown))
        self.assertTrue(any("https://open-meteo.com/" in node.value for node in app.markdown))
        app.run()
        self.assertEqual(self.request.call_count, 1)
        self.request.side_effect = None
        app.button(key="refresh_weather").click().run()
        self.assertEqual(app.session_state["weather_result"]["status"], "ok")

    def test_expired_session_reading_stops_showing_current_temperature(self):
        app = weather_page()
        reading = self.client.get_weather("Pokhara")
        reading["expires_at"] = (utc_now() - timedelta(seconds=1)).isoformat()
        app.session_state["weather_result"] = reading
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("needs a refresh" in node.value for node in app.info))
        self.assertFalse(
            any('class="weather-temperature"' in node.value for node in app.markdown)
        )

    def test_saved_reading_from_previous_provider_requires_refresh(self):
        app = weather_page()
        reading = self.client.get_weather("Pokhara")
        reading["provider"] = "previous provider"
        app.session_state["weather_result"] = reading
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("needs a refresh" in node.value for node in app.info))
        self.assertFalse(
            any('class="weather-temperature"' in node.value for node in app.markdown)
        )
        app.button(key="refresh_weather").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["weather_result"]["provider"], "Open-Meteo")

    def test_weather_in_journeys_and_download_keeps_planning_output(self):
        journeys = build_journeys(DEFAULT_PREFERENCES, prioritize_weather=True)
        self.assertEqual(len(journeys), 3)
        for item in journeys:
            self.assertTrue(item["recommendation"]["weather_order_applied"])
            self.assertEqual(
                item["recommendation"]["weather"]["destination"],
                item["destination"]["name"],
            )
            self.assertEqual(len(item["itinerary"]["days"]), 5)
        download = journey_markdown(journeys[0])
        self.assertIn("## Weather at planning time", download)
        self.assertIn("22°C", download)
        self.assertIn("https://open-meteo.com/", download)
        self.assertIn("## Estimated budget", download)

    def test_discover_weather_option_reaches_service_and_shows_conditions(self):
        app = (
            AppTest.from_file(str(APP), default_timeout=60)
            .run()
            .switch_page("pages/plan.py")
            .run()
        )
        for _ in range(6):
            app.button(key="planner_continue").click().run()
        app.checkbox(key="pref_prioritize_weather").check()
        app.button(key="find_journey").click().run()
        self.assertFalse(app.exception)
        self.assertTrue(
            app.session_state["submitted_preferences"]["prioritize_weather"]
        )
        self.assertTrue(
            all(
                item["recommendation"]["weather_order_applied"]
                for item in app.session_state["journeys"]
            )
        )
        self.assertTrue(
            any(
                "Excellent conditions for travel" in node.value for node in app.markdown
            )
        )

    def test_external_condition_text_is_escaped(self):
        reading = self.client.get_weather("Pokhara")
        reading["condition"] = '<img src=x onerror="alert(1)">'
        html = weather_summary_html(reading)
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img", html)


if __name__ == "__main__":
    unittest.main()
