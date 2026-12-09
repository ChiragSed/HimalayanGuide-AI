"""Open-Meteo current conditions and today's forecast for catalog locations.

Requests use HTTPS and catalog coordinates. The bounded in-memory cache contains
only normalized weather; raw URLs and provider errors are never logged.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from http.client import HTTPException
import json
from threading import RLock
from typing import Any, Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from config.settings import WeatherSettings
from database.database import load_destinations, DEFAULT_DESTINATIONS_PATH
from src.travel_planning import resolve_destination
from src.weather.suitability import (
    bounded_number,
    travel_suitability_score,
    unknown_suitability,
)

ENDPOINT = "https://api.open-meteo.com/v1/forecast"
NEPAL_TIME = timezone(timedelta(hours=5, minutes=45))
CACHE_TTL = timedelta(minutes=10)
MAX_OBSERVATION_AGE = timedelta(hours=2)
MAX_RESPONSE_BYTES = 2_000_000
UNAVAILABLE_MESSAGE = "Weather data is temporarily unavailable."
CONDITIONS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    97: "Heavy thunderstorm",
    99: "Thunderstorm with heavy hail",
}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@lru_cache(maxsize=1)
def _destination_catalog(modified: int, size: int) -> tuple[dict, ...]:
    return tuple(load_destinations())


def destination_catalog() -> tuple[dict, ...]:
    stamp = DEFAULT_DESTINATIONS_PATH.stat()
    return _destination_catalog(stamp.st_mtime_ns, stamp.st_size)


def _timestamp(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (ValueError, TypeError):
        return None


def weather_is_fresh(
    weather: Mapping[str, Any], *, now: datetime | None = None
) -> bool:
    now = now or utc_now()
    observed, expires = (
        _timestamp(weather.get("observed_at")),
        _timestamp(weather.get("expires_at")),
    )
    return bool(
        weather.get("status") in {"ok", "partial"}
        and weather.get("provider") == "Open-Meteo"
        and observed
        and expires
        and now < expires
        and -timedelta(minutes=5) <= now - observed < MAX_OBSERVATION_AGE
        and (
            weather.get("forecast_date")
            in {None, now.astimezone(NEPAL_TIME).date().isoformat()}
        )
    )


def weather_for_display(
    weather: Mapping[str, Any], *, now: datetime | None = None
) -> dict:
    """Prevent session-state snapshots from appearing live after their expiry."""
    result = deepcopy(dict(weather))
    if result.get("provider") != "Open-Meteo":
        previous_success = result.get("status") in {"ok", "partial"}
        message = (
            "Weather needs a refresh. Check again for current conditions."
            if previous_success
            else UNAVAILABLE_MESSAGE
        )
        result.update(
            provider="Open-Meteo",
            status="stale" if previous_success else "unavailable",
            message=message,
            suitability=unknown_suitability(message),
        )
        return result
    if result.get("status") in {"ok", "partial"} and not weather_is_fresh(
        result, now=now
    ):
        result.update(
            status="stale",
            message="Weather needs a refresh. Check again for current conditions.",
            suitability=unknown_suitability("This weather reading has expired."),
        )
    return result


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep weather requests on the configured HTTPS endpoint.
        return None


def _request_json(params: Mapping[str, str], timeout: float) -> dict:
    request = Request(
        f"{ENDPOINT}?{urlencode(params)}", headers={"Accept": "application/json"}
    )
    with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("Response too large")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("Invalid weather response")
    return payload


def _condition(value: Any) -> tuple[str | None, int | None]:
    if not isinstance(value, int) or isinstance(value, bool):
        return None, None
    return CONDITIONS.get(value), value


def _epoch_timestamp(value: Any) -> datetime | None:
    # timeformat=unixtime returns UTC seconds even when a timezone is requested.
    epoch = bounded_number(value, 0, 32_503_680_000)
    return datetime.fromtimestamp(epoch, tz=timezone.utc) if epoch is not None else None


def _today_forecast(payload: dict, today: date) -> dict:
    daily = payload.get("daily")
    if not isinstance(daily, dict) or not isinstance(daily.get("time"), list):
        return {}
    for index, value in enumerate(daily["time"]):
        moment = _epoch_timestamp(value)
        if moment is None or moment.astimezone(NEPAL_TIME).date() != today:
            continue
        return {
            key: values[index]
            for key, values in daily.items()
            if isinstance(values, list) and len(values) > index
        }
    return {}


class WeatherClient:
    """Inject settings, request function, or UTC clock for offline tests.

    Successful readings live for at most ten minutes, two hours from observation,
    or Nepal midnight, whichever comes first. Failures never return stale success.
    """

    def __init__(
        self,
        settings: WeatherSettings | None = None,
        *,
        request_json: Callable | None = None,
        clock: Callable[[], datetime] = utc_now,
        catalog: tuple[dict, ...] | None = None,
    ):
        self._settings = settings
        self._request = request_json or _request_json
        self._clock = clock
        self._catalog = catalog
        self._cache: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = RLock()

    @staticmethod
    def _empty(destination: dict, status: str, message: str) -> dict:
        return {
            "destination": destination["name"],
            "destination_id": destination["destination_id"],
            "status": status,
            "temperature": None,
            "temperature_unit": "C",
            "feels_like": None,
            "condition": None,
            "condition_code": None,
            "humidity": None,
            "rain_probability": None,
            "rain_probability_period": "today",
            "forecast_date": None,
            "wind_kph": None,
            "precipitation_mm": None,
            "rain_mm": None,
            "current_interval_seconds": None,
            "forecast_maxwind_kph": None,
            "forecast_condition": None,
            "forecast_condition_code": None,
            "observed_at": None,
            "fetched_at": None,
            "expires_at": None,
            "location_name": None,
            "provider": "Open-Meteo",
            "is_cached": False,
            "message": message,
            "suitability": unknown_suitability(message),
        }

    def _normalize(self, payload: dict, destination: dict, now: datetime) -> dict:
        result = self._empty(
            destination,
            "partial",
            "Some weather fields are unavailable; suitability cannot be assessed.",
        )
        current = payload["current"]
        observed = _epoch_timestamp(current.get("time"))
        if observed is None:
            raise ValueError("Missing observation timestamp")
        if not -timedelta(minutes=5) <= now - observed < MAX_OBSERVATION_AGE:
            raise ValueError("Observation is stale")
        today = now.astimezone(NEPAL_TIME).date()
        day = _today_forecast(payload, today)
        condition, code = _condition(current.get("weather_code"))
        forecast_condition, forecast_code = _condition(day.get("weather_code"))
        midnight = datetime.combine(
            today + timedelta(days=1), datetime.min.time(), tzinfo=NEPAL_TIME
        )
        result.update(
            temperature=bounded_number(current.get("temperature_2m"), -90, 65),
            feels_like=bounded_number(current.get("apparent_temperature"), -120, 90),
            condition=condition,
            condition_code=code,
            humidity=bounded_number(current.get("relative_humidity_2m"), 0, 100),
            rain_probability=bounded_number(
                day.get("precipitation_probability_max"), 0, 100
            ),
            wind_kph=bounded_number(current.get("wind_speed_10m"), 0, 500),
            precipitation_mm=bounded_number(current.get("precipitation"), 0, 1000),
            rain_mm=bounded_number(current.get("rain"), 0, 1000),
            current_interval_seconds=bounded_number(current.get("interval"), 1, 3600),
            forecast_maxwind_kph=bounded_number(day.get("wind_speed_10m_max"), 0, 500),
            forecast_condition=forecast_condition,
            forecast_condition_code=forecast_code,
            forecast_date=today.isoformat() if day else None,
            observed_at=observed.isoformat(),
            fetched_at=now.isoformat(),
            expires_at=min(
                now + CACHE_TTL, observed + MAX_OBSERVATION_AGE, midnight
            ).isoformat(),
            location_name=destination["name"],
        )
        if all(
            result.get(key) is not None
            for key in (
                "temperature",
                "humidity",
                "rain_probability",
                "condition",
                "condition_code",
                "wind_kph",
                "forecast_maxwind_kph",
                "forecast_condition",
                "forecast_condition_code",
            )
        ):
            result.update(
                status="ok", message="Current conditions and today's forecast."
            )
        result["suitability"] = travel_suitability_score(result)
        return result

    def get_weather(self, destination: Any, *, refresh: bool = False) -> dict:
        place = resolve_destination(
            destination,
            self._catalog if self._catalog is not None else destination_catalog(),
        )
        try:
            settings = (
                self._settings if self._settings is not None else WeatherSettings.load()
            )
        except ValueError:
            return self._empty(place, "unavailable", UNAVAILABLE_MESSAGE)
        now = self._clock()
        cache_key = (
            place["destination_id"],
            place["latitude"],
            place["longitude"],
        )
        with self._lock:
            cached = self._cache.get(cache_key)
            if not refresh and cached and weather_is_fresh(cached, now=now):
                self._cache.move_to_end(cache_key)
                return {**deepcopy(cached), "is_cached": True}
            self._cache.pop(cache_key, None)
        try:
            payload = self._request(
                {
                    "latitude": str(place["latitude"]),
                    "longitude": str(place["longitude"]),
                    "current": (
                        "temperature_2m,relative_humidity_2m,apparent_temperature,"
                        "weather_code,wind_speed_10m,precipitation,rain"
                    ),
                    "daily": (
                        "precipitation_probability_max,weather_code,wind_speed_10m_max"
                    ),
                    "forecast_days": "1",
                    "timezone": "Asia/Kathmandu",
                    "timeformat": "unixtime",
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "precipitation_unit": "mm",
                },
                settings.timeout_seconds,
            )
            result = self._normalize(payload, place, self._clock())
        except HTTPError as error:
            error.close()
            return self._empty(place, "unavailable", UNAVAILABLE_MESSAGE)
        except (URLError, TimeoutError, OSError, HTTPException):
            return self._empty(place, "unavailable", UNAVAILABLE_MESSAGE)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return self._empty(place, "unavailable", UNAVAILABLE_MESSAGE)
        with self._lock:
            self._cache[cache_key] = deepcopy(result)
            self._cache.move_to_end(cache_key)
            while len(self._cache) > 128:
                self._cache.popitem(last=False)
        return result


_DEFAULT_CLIENT = WeatherClient()


def get_weather(
    destination: Any, *, refresh: bool = False, client: WeatherClient | None = None
) -> dict:
    """Return Celsius temperature, condition, humidity and today's rain percentage.

    Accepts catalog names, aliases (e.g. Pokhara), IDs, and recommendation dicts.
    Unavailable measurements are None; invalid destinations raise ValueError.
    """
    return (client or _DEFAULT_CLIENT).get_weather(destination, refresh=refresh)
