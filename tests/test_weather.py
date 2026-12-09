"""Weather provider, freshness, scoring, and recommendation tests without HTTP."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from config.settings import WeatherSettings
from src.weather.recommendations import enrich_recommendations
from src.weather.weather_api import (
    MAX_RESPONSE_BYTES,
    NEPAL_TIME,
    WeatherClient,
    _request_json,
    get_weather,
    travel_suitability_score,
    utc_now,
    weather_for_display,
    weather_is_fresh,
)


def payload(now=None, **overrides):
    now = now or utc_now()
    midnight = datetime.combine(
        now.astimezone(NEPAL_TIME).date(), datetime.min.time(), tzinfo=NEPAL_TIME
    )
    result = {
        "timezone": "Asia/Kathmandu",
        "utc_offset_seconds": 20700,
        "current": {
            "time": int(now.timestamp()),
            "interval": 900,
            "temperature_2m": 22,
            "apparent_temperature": 23.3,
            "relative_humidity_2m": 50,
            "weather_code": 0,
            "wind_speed_10m": 8,
            "precipitation": 0,
            "rain": 0,
        },
        "daily": {
            "time": [int(midnight.timestamp())],
            "precipitation_probability_max": [10],
            "wind_speed_10m_max": [12],
            "weather_code": [0],
        },
    }
    result["current"].update(overrides)
    return result


def fixture_client(now=None, data=None):
    request = Mock(return_value=data if data is not None else payload(now))
    kwargs = {"clock": lambda: now} if now is not None else {}
    return (
        WeatherClient(WeatherSettings(), request_json=request, **kwargs),
        request,
    )


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 9, 30, 6, 0, tzinfo=timezone.utc)

    def test_catalog_coordinates_and_required_fields(self):
        client, request = fixture_client(self.now)
        result = get_weather("Pokhara", client=client)
        self.assertEqual(result["destination"], "Pokhara Lakeside")
        self.assertEqual(
            [
                result[k]
                for k in ("temperature", "condition", "humidity", "rain_probability")
            ],
            [22, "Clear sky", 50, 10],
        )
        self.assertEqual(result["suitability"]["label"], "Excellent")
        self.assertEqual(result["rain_probability_period"], "today")
        self.assertEqual(result["provider"], "Open-Meteo")
        self.assertEqual(result["feels_like"], 23.3)
        self.assertEqual(result["precipitation_mm"], 0)
        self.assertEqual(result["rain_mm"], 0)
        self.assertEqual(result["current_interval_seconds"], 900)
        self.assertEqual(result["observed_at"], self.now.isoformat())
        params, timeout = request.call_args.args
        self.assertEqual(params["latitude"], "28.2096")
        self.assertEqual(params["longitude"], "83.9595")
        self.assertEqual(params["forecast_days"], "1")
        self.assertEqual(params["timezone"], "Asia/Kathmandu")
        self.assertEqual(params["timeformat"], "unixtime")
        self.assertEqual(params["temperature_unit"], "celsius")
        self.assertEqual(params["wind_speed_unit"], "kmh")
        self.assertEqual(params["precipitation_unit"], "mm")
        self.assertEqual(
            set(params["current"].split(",")),
            {
                "temperature_2m", "relative_humidity_2m", "apparent_temperature",
                "weather_code", "wind_speed_10m", "precipitation", "rain",
            },
        )
        self.assertEqual(
            set(params["daily"].split(",")),
            {"precipitation_probability_max", "weather_code", "wind_speed_10m_max"},
        )
        self.assertEqual(timeout, 8)
        request.reset_mock()
        client.get_weather(
            {"destination": "Pokhara", "latitude": 0, "longitude": 0}, refresh=True
        )
        self.assertEqual(request.call_args.args[0]["latitude"], params["latitude"])
        self.assertEqual(request.call_args.args[0]["longitude"], params["longitude"])

    def test_unknown_destination_rejected_before_network(self):
        client, request = fixture_client(self.now)
        with self.assertRaises(ValueError):
            client.get_weather("Atlantis")
        request.assert_not_called()

    def test_default_settings_enable_requests_and_invalid_settings_are_graceful(self):
        client, request = fixture_client(self.now)
        self.assertEqual(client.get_weather("Pokhara")["status"], "ok")
        request.assert_called_once()
        request.reset_mock()
        with patch(
            "config.settings.WeatherSettings.load",
            side_effect=ValueError("bad setting"),
        ):
            result = WeatherClient(request_json=request).get_weather("Pokhara")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["message"], "Weather data is temporarily unavailable.")
        self.assertIsNone(result["temperature"])
        self.assertIsNone(result["suitability"]["score"])
        request.assert_not_called()

    def test_cache_returns_copies_and_force_refresh_bypasses_it(self):
        client, request = fixture_client(self.now)
        first = client.get_weather("Pokhara")
        first["suitability"]["reasons"].clear()
        second = client.get_weather("Pokhara")
        self.assertTrue(second["is_cached"])
        self.assertTrue(second["suitability"]["reasons"])
        self.assertEqual(request.call_count, 1)
        self.assertFalse(client.get_weather("Pokhara", refresh=True)["is_cached"])
        self.assertEqual(request.call_count, 2)

    def test_cache_expiry_and_failed_refresh_do_not_return_stale_success(self):
        moment = [self.now]
        request = Mock(return_value=payload(self.now))
        client = WeatherClient(
            WeatherSettings(),
            request_json=request,
            clock=lambda: moment[0],
        )
        first = client.get_weather("Pokhara")
        moment[0] += timedelta(minutes=10)
        request.side_effect = TimeoutError("secret URL")
        result = client.get_weather("Pokhara")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(weather_for_display(first, now=moment[0])["status"], "stale")
        self.assertIsNone(
            weather_for_display(first, now=moment[0])["suitability"]["score"]
        )

    def test_timeout_settings_reload_without_discarding_fresh_cache(self):
        request = Mock(return_value=payload(self.now))
        client = WeatherClient(request_json=request, clock=lambda: self.now)
        with patch(
            "config.settings.WeatherSettings.load",
            side_effect=[
                WeatherSettings(timeout_seconds=7),
                WeatherSettings(timeout_seconds=9),
                WeatherSettings(timeout_seconds=9),
            ],
        ):
            client.get_weather("Pokhara")
            self.assertTrue(client.get_weather("Pokhara")["is_cached"])
            client.get_weather("Pokhara", refresh=True)
        self.assertEqual(request.call_count, 2)
        self.assertEqual([call.args[1] for call in request.call_args_list], [7, 9])

    def test_forecast_and_cache_use_nepal_date_at_midnight(self):
        before = datetime(2026, 9, 30, 18, 14, 30, tzinfo=timezone.utc)
        data = payload(before)
        client, _ = fixture_client(before, data)
        result = client.get_weather("Pokhara")
        self.assertTrue(weather_is_fresh(result, now=before))
        self.assertFalse(weather_is_fresh(result, now=before + timedelta(seconds=31)))
        self.assertEqual(result["forecast_date"], "2026-09-30")
        data["daily"]["time"][0] -= 24 * 60 * 60
        client, _ = fixture_client(before, data)
        self.assertIsNone(client.get_weather("Pokhara")["rain_probability"])

    def test_zero_rain_is_valid_missing_rain_is_not_zero(self):
        for value, status in [
            (0, "ok"),
            (None, "partial"),
            (101, "partial"),
            (True, "partial"),
            ("nan", "partial"),
        ]:
            with self.subTest(value=value):
                data = payload(self.now)
                data["daily"]["precipitation_probability_max"][0] = value
                client, _ = fixture_client(self.now, data)
                result = client.get_weather("Pokhara")
                self.assertEqual(result["status"], status)
                if status == "partial":
                    self.assertIsNone(result["rain_probability"])
                    self.assertIsNone(result["suitability"]["score"])
                else:
                    self.assertEqual(result["rain_probability"], 0)

    def test_stale_future_and_invalid_observations_rejected(self):
        for epoch in [
            (self.now - timedelta(hours=2)).timestamp(),
            (self.now + timedelta(minutes=6)).timestamp(),
            None,
            True,
            "nan",
        ]:
            with self.subTest(epoch=epoch):
                client, _ = fixture_client(self.now, payload(self.now, time=epoch))
                self.assertEqual(client.get_weather("Pokhara")["status"], "unavailable")

    def test_api_and_payload_errors_are_sanitized(self):
        failures = [
            TimeoutError("test-secret"),
            URLError("test-secret"),
            ValueError("test-secret"),
            *[
                HTTPError(
                    "https://example.invalid/?failure=test-secret",
                    code,
                    "test-secret",
                    {},
                    io.BytesIO(),
                )
                for code in (401, 403, 429, 500)
            ],
        ]
        for failure in failures:
            with self.subTest(error=type(failure).__name__):
                request = Mock(side_effect=failure)
                client = WeatherClient(WeatherSettings(), request_json=request)
                result = client.get_weather("Pokhara")
                self.assertEqual(result["status"], "unavailable")
                self.assertEqual(
                    result["message"], "Weather data is temporarily unavailable."
                )
                self.assertNotIn("test-secret", json.dumps(result))
        for data in (
            {},
            {"current": None},
            {"current": []},
            {"error": {"message": "test-secret"}},
        ):
            client, _ = fixture_client(self.now, data)
            self.assertEqual(client.get_weather("Pokhara")["status"], "unavailable")

    def test_transport_uses_https_encodes_parameters_and_limits_response(self):
        opener = Mock()
        opener.open.return_value.__enter__ = Mock(
            return_value=io.BytesIO(json.dumps(payload(self.now)).encode())
        )
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch("src.weather.weather_api.build_opener", return_value=opener):
            result = _request_json(
                {
                    "latitude": "28.2096", "longitude": "83.9595",
                    "timezone": "Asia/Kathmandu",
                },
                8,
            )
        self.assertIn("current", result)
        self.assertTrue(
            opener.open.call_args.args[0].full_url.startswith(
                "https://api.open-meteo.com/v1/forecast?"
            )
        )
        self.assertIn("timezone=Asia%2FKathmandu", opener.open.call_args.args[0].full_url)
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 8)
        opener.open.return_value.__enter__.return_value = io.BytesIO(
            b"x" * (MAX_RESPONSE_BYTES + 1)
        )
        with patch("src.weather.weather_api.build_opener", return_value=opener):
            with self.assertRaises(ValueError):
                _request_json({"latitude": "28.2096", "longitude": "83.9595"}, 8)

    def test_timeout_settings_are_independent_and_respect_environment_precedence(self):
        with TemporaryDirectory() as directory:
            env = Path(directory) / ".env"
            env.write_text(
                "WEATHER_TIMEOUT_SECONDS=7\nGEMINI_TIMEOUT_SECONDS=bad",
                encoding="utf-8",
            )
            self.assertEqual(WeatherSettings.load(env, environ={}).timeout_seconds, 7)
            settings = WeatherSettings.load(
                env, environ={"WEATHER_TIMEOUT_SECONDS": "9"}
            )
            self.assertEqual(settings.timeout_seconds, 9)
            self.assertEqual(vars(settings), {"timeout_seconds": 9})
            for value in ("NaN", "inf", "0", "31", "bad"):
                with self.assertRaises(ValueError):
                    WeatherSettings.load(
                        env, environ={"WEATHER_TIMEOUT_SECONDS": value}
                    )

    def test_previous_provider_session_readings_are_stale(self):
        client, _ = fixture_client(self.now)
        reading = client.get_weather("Pokhara")
        reading["provider"] = "previous provider"
        self.assertFalse(weather_is_fresh(reading, now=self.now))
        self.assertEqual(weather_for_display(reading, now=self.now)["status"], "stale")
        self.assertIsNone(
            weather_for_display(reading, now=self.now)["suitability"]["score"]
        )
        self.assertEqual(weather_for_display(reading, now=self.now)["provider"], "Open-Meteo")

    def test_previous_provider_failure_messages_are_replaced(self):
        for status in ("not_configured", "unavailable", "stale"):
            previous = {
                "provider": "previous provider",
                "status": status,
                "message": "obsolete setup instructions",
                "suitability": {"score": None, "reasons": ["obsolete setup instructions"]},
            }
            with self.subTest(status=status):
                displayed = weather_for_display(previous, now=self.now)
                self.assertEqual(displayed["status"], "unavailable")
                self.assertEqual(displayed["provider"], "Open-Meteo")
                self.assertEqual(
                    displayed["message"], "Weather data is temporarily unavailable."
                )
                self.assertIsNone(displayed["suitability"]["score"])
                self.assertNotIn("obsolete setup instructions", json.dumps(displayed))
                self.assertNotIn("previous provider", json.dumps(displayed))
                self.assertEqual(previous["message"], "obsolete setup instructions")

    def test_wmo_conditions_and_missing_optional_measurements(self):
        client, _ = fixture_client(self.now, payload(self.now, weather_code=97))
        result = client.get_weather("Pokhara")
        self.assertEqual(result["condition"], "Heavy thunderstorm")
        self.assertEqual(result["suitability"]["label"], "Poor")
        data = payload(self.now)
        del data["current"]["apparent_temperature"]
        client, _ = fixture_client(self.now, data)
        result = client.get_weather("Pokhara")
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["feels_like"])
        for code in (True, 9999, None):
            client, _ = fixture_client(self.now, payload(self.now, weather_code=code))
            result = client.get_weather("Pokhara")
            self.assertEqual(result["status"], "partial")
            self.assertIsNone(result["suitability"]["score"])


class SuitabilityTests(unittest.TestCase):
    def setUp(self):
        client, _ = fixture_client()
        self.weather = client.get_weather("Pokhara")

    def test_clear_mild_weather_is_excellent(self):
        self.assertEqual(travel_suitability_score(self.weather)["label"], "Excellent")

    def test_rain_temperature_wind_and_humidity_affect_suitability(self):
        for changes, label in [
            ({"rain_probability": 60}, "Fair"),
            ({"rain_probability": 90}, "Poor"),
            ({"temperature": -15}, "Poor"),
            ({"temperature": 45}, "Poor"),
            ({"wind_kph": 65}, "Poor"),
            ({"forecast_maxwind_kph": 65}, "Poor"),
            ({"temperature": 30, "humidity": 95}, "Good"),
        ]:
            with self.subTest(changes=changes):
                result = travel_suitability_score({**self.weather, **changes})
                self.assertEqual(result["label"], label)
                self.assertTrue(0 <= result["score"] <= 100)
                self.assertTrue(result["reasons"])

    def test_adverse_forecast_outweighs_clear_current_skies(self):
        for code in (95, 97, 65, 73, 67):
            self.assertEqual(
                travel_suitability_score(
                    {**self.weather, "forecast_condition_code": code}
                )["label"],
                "Poor",
            )

    def test_unknown_values_never_receive_good_rating(self):
        for changes in (
            {"temperature": None},
            {"humidity": float("nan")},
            {"rain_probability": True},
            {"condition_code": 9999},
            {"condition_code": True},
            {"status": "stale"},
            {"forecast_maxwind_kph": None},
        ):
            self.assertIsNone(
                travel_suitability_score({**self.weather, **changes})["score"]
            )


class WeatherRecommendationTests(unittest.TestCase):
    def setUp(self):
        self.recommendations = [
            {
                "destination": "Pokhara",
                "match_score": 94,
                "reasons": ["Fits your interests"],
            },
            {
                "destination": "Chitwan",
                "match_score": 90,
                "reasons": ["Fits your interests"],
            },
        ]

    def test_weather_is_attached_without_changing_ml_scores_or_inputs(self):
        client, _ = fixture_client()
        original = deepcopy(self.recommendations)
        results = enrich_recommendations(self.recommendations, client=client)
        self.assertEqual(self.recommendations, original)
        self.assertEqual([r["match_score"] for r in results], [94, 90])
        self.assertTrue(all(r["weather"]["status"] == "ok" for r in results))
        self.assertFalse(any(r["weather_order_applied"] for r in results))

    def test_optional_weather_order_and_failure_fallback(self):
        client, _ = fixture_client()
        good = client.get_weather("Chitwan")
        poor = {
            **client.get_weather("Pokhara"),
            "suitability": {"score": 20, "label": "Poor", "reasons": []},
        }

        def lookup(item, **kwargs):
            return poor if item["destination"] == "Pokhara" else good

        with patch("src.weather.recommendations.get_weather", side_effect=lookup):
            results = enrich_recommendations(
                self.recommendations, prioritize_weather=True
            )
        self.assertEqual([r["destination"] for r in results], ["Chitwan", "Pokhara"])
        self.assertEqual(results[0]["match_score"], 90)
        self.assertAlmostEqual(results[1]["weather_adjusted_score"], 79.2)
        self.assertTrue(all(r["weather_order_applied"] for r in results))
        poor.update(status="unavailable", suitability={"score": None})
        with patch("src.weather.recommendations.get_weather", side_effect=lookup):
            results = enrich_recommendations(
                self.recommendations, prioritize_weather=True
            )
        self.assertEqual([r["destination"] for r in results], ["Pokhara", "Chitwan"])
        self.assertFalse(any(r["weather_order_applied"] for r in results))

    def test_network_failure_keeps_recommendations_usable(self):
        results = enrich_recommendations(
            self.recommendations,
            prioritize_weather=True,
            client=WeatherClient(
                WeatherSettings(), request_json=Mock(side_effect=TimeoutError)
            ),
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["weather"]["status"] == "unavailable" for r in results))


if __name__ == "__main__":
    unittest.main()
