"""Server-side HeiGIT road routing and an explicitly labeled outline boundary."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from numbers import Real
from threading import RLock
import time
from typing import Callable, Mapping, Protocol

import httpx

from config.settings import RoutingSettings

HEIGIT_DIRECTIONS_ENDPOINT = "https://api.heigit.org/openrouteservice/v2/directions/"
ROAD_ROUTING_UNAVAILABLE = "Road routing unavailable — showing destination order only."
ROUTING_UNAVAILABLE_MESSAGE = (
    "Live road routing is temporarily unavailable. "
    "The destination order is still shown on the map."
)
CACHE_TTL_SECONDS = 600.0
MAX_CACHE_ENTRIES = 128
MAX_RESPONSE_BYTES = 8_000_000
MAX_GEOMETRY_POINTS = 100_000
MAX_SNAP_DISTANCE_METERS = 1000.0


@dataclass(frozen=True)
class RoutePoint:
    name: str
    latitude: float
    longitude: float
    destination_id: int | None = None
    role: str = "attraction"

    @property
    def coordinates(self) -> tuple[float, float]:
        return self.latitude, self.longitude


@dataclass(frozen=True)
class RouteGeometry:
    """Coordinates are latitude/longitude, including for future API adapters.

    A road/walking provider must return its actual path and verified distance and
    duration. GeoJSON/provider longitude-first coordinates must be converted.
    """

    coordinates: tuple[tuple[float, float], ...]
    source: str
    kind: str = "outline"
    distance_km: float | None = None
    duration_minutes: float | None = None
    profile: str | None = None
    way_points: tuple[int, ...] | None = None
    fallback_message: str | None = None


class RouteProvider(Protocol):
    def route(self, points: tuple[RoutePoint, ...]) -> RouteGeometry:
        """Connect points in their supplied order without inventing directions."""
        ...


class OutlineRouteProvider:
    """An ordered sightseeing outline requiring no external routing service."""

    def route(self, points: tuple[RoutePoint, ...]) -> RouteGeometry:
        return RouteGeometry(
            tuple(point.coordinates for point in points), source="Selected stops"
        )


class RoutingUnavailableError(RuntimeError):
    """A sanitized failure: neither response bodies nor credentials escape."""

    def __init__(self, reason_code: str = "unavailable"):
        self.reason_code = (
            reason_code if reason_code in {
                "missing_key", "configuration", "invalid_coordinates", "no_route",
                "timeout", "unauthorized", "rate_limited", "invalid_response",
            } else "unavailable"
        )
        self.friendly_message = ROUTING_UNAVAILABLE_MESSAGE
        super().__init__(self.friendly_message)


# A neutral name lets the service depend on the routing boundary, not HTTPX.
RouteProviderError = RoutingUnavailableError


def _number(value, lower: float, upper: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError("Invalid routing number.")
    return float(value)


def _coordinates(latitude, longitude) -> tuple[float, float]:
    # Match the destination catalog's Nepal bounding box. This also catches
    # reversed coordinates before any paid/authenticated HTTP request.
    return _number(latitude, 26, 31), _number(longitude, 80, 89)


def _distance_meters(first, second) -> float:
    lat1, lon1 = map(math.radians, first)
    lat2, lon2 = map(math.radians, second)
    term = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6_371_008.8 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, term))))


class HeiGITRouteProvider:
    """Request actual road/path geometry; the service owns outline fallbacks.

    With no explicit settings, reload configuration for each request so a key
    removed or rotated in .env cannot reuse a previous credential's cached route.
    Cache only immutable, validated successes, for ten minutes by default.
    """

    def __init__(
        self,
        settings: RoutingSettings | None = None,
        *,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.monotonic,
        cache_ttl_seconds: float = CACHE_TTL_SECONDS,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
    ):
        self._settings = settings
        self._client = client
        self._clock = clock
        self._cache_ttl = _number(cache_ttl_seconds, 1, 3600)
        if type(max_cache_entries) is not int or not 1 <= max_cache_entries <= 512:
            raise ValueError("Route cache size must be an integer from 1 to 512.")
        self._max_cache_entries = max_cache_entries
        self._cache: OrderedDict[tuple, tuple[float, RouteGeometry]] = OrderedDict()
        self._lock = RLock()

    @property
    def settings(self) -> RoutingSettings:
        return self._settings if self._settings is not None else RoutingSettings.load()

    @property
    def profile(self) -> str:
        try:
            return self.settings.profile
        except (ValueError, OSError):
            return "driving-car"

    def route(
        self, points: tuple[RoutePoint, ...], *, refresh: bool = False
    ) -> RouteGeometry:
        try:
            if not 2 <= len(points) <= 50:
                raise ValueError("Directions need two to fifty coordinates.")
            coordinates = tuple(_coordinates(p.latitude, p.longitude) for p in points)
        except (ValueError, TypeError, AttributeError):
            raise RoutingUnavailableError("invalid_coordinates") from None
        try:
            settings = self.settings
        except (ValueError, OSError):
            raise RoutingUnavailableError("configuration") from None
        if not settings.configured:
            raise RoutingUnavailableError("missing_key")
        # Cache coordinates, transport profile and credential namespace. Names
        # and catalog IDs do not alter the requested geometry.
        credential_namespace = hashlib.sha256(settings.api_key.strip().encode()).digest()
        key = (coordinates, settings.profile, credential_namespace)
        with self._lock:
            now = self._clock()
            for expired in [k for k, (until, _) in self._cache.items() if until <= now]:
                del self._cache[expired]
            if refresh:
                # A failed explicit refresh must not leave an old success that
                # could appear current on the next rerun.
                self._cache.pop(key, None)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key][1]
            geometry = self._request(coordinates, settings)
            self._cache[key] = (self._clock() + self._cache_ttl, geometry)
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
            return geometry

    def _request(self, coordinates, settings: RoutingSettings) -> RouteGeometry:
        url = f"{HEIGIT_DIRECTIONS_ENDPOINT}{settings.profile}/geojson"
        body = {
            "coordinates": [[longitude, latitude] for latitude, longitude in coordinates],
            "units": "m",
            "instructions": False,
            "radiuses": [MAX_SNAP_DISTANCE_METERS] * len(coordinates),
        }
        headers = {
            "Authorization": settings.api_key.strip(),
            "Accept": "application/geo+json, application/json",
        }
        try:
            if self._client is None:
                with httpx.Client(follow_redirects=False) as client:
                    response = client.post(url, json=body, headers=headers,
                                           timeout=settings.timeout_seconds)
            else:
                response = self._client.post(
                    url, json=body, headers=headers,
                    timeout=settings.timeout_seconds, follow_redirects=False,
                )
            if response.status_code != 200:
                reason = {401: "unauthorized", 403: "unauthorized",
                          429: "rate_limited", 404: "no_route"}.get(
                              response.status_code, "unavailable")
                raise RoutingUnavailableError(reason)
            if len(response.content) > MAX_RESPONSE_BYTES:
                raise RoutingUnavailableError("invalid_response")
            return self._parse(response.json(), coordinates, settings.profile)
        except RoutingUnavailableError:
            raise
        except (httpx.TimeoutException, TimeoutError):
            raise RoutingUnavailableError("timeout") from None
        except (httpx.HTTPError, OSError, ValueError, TypeError, KeyError,
                IndexError, OverflowError):
            raise RoutingUnavailableError("invalid_response") from None

    @staticmethod
    def _parse(payload, requested, profile: str) -> RouteGeometry:
        if not isinstance(payload, Mapping) or payload.get("type") != "FeatureCollection":
            raise ValueError("Invalid routing response.")
        features = payload.get("features")
        if not isinstance(features, list) or not features:
            raise RoutingUnavailableError("no_route")
        feature = features[0]
        if not isinstance(feature, Mapping) or feature.get("type") != "Feature":
            raise ValueError("Invalid route feature.")
        geometry, properties = feature.get("geometry"), feature.get("properties")
        if (not isinstance(geometry, Mapping) or geometry.get("type") != "LineString"
                or not isinstance(properties, Mapping)):
            raise ValueError("Invalid route geometry.")
        path = geometry.get("coordinates")
        if not isinstance(path, list) or not 2 <= len(path) <= MAX_GEOMETRY_POINTS:
            raise ValueError("Invalid route path.")
        coordinates = []
        for position in path:
            if not isinstance(position, (list, tuple)) or not 2 <= len(position) <= 3:
                raise ValueError("Invalid path coordinates.")
            coordinates.append(_coordinates(position[1], position[0]))
        summary = properties.get("summary")
        if not isinstance(summary, Mapping):
            raise ValueError("Missing route metrics.")
        distance = _number(summary.get("distance"), 0, 1_000_000_000)
        duration = _number(summary.get("duration"), 0, 60_000_000)
        if any(point != requested[0] for point in requested[1:]) and (
            distance == 0 or duration == 0
        ):
            raise ValueError("Missing travel distance or duration.")
        if (_distance_meters(coordinates[0], requested[0]) > MAX_SNAP_DISTANCE_METERS
                or _distance_meters(coordinates[-1], requested[-1]) > MAX_SNAP_DISTANCE_METERS):
            raise ValueError("Route endpoints do not match the requested stops.")
        way_points = properties.get("way_points")
        if way_points is not None:
            if (not isinstance(way_points, list) or len(way_points) != len(requested)
                    or any(type(index) is not int or not 0 <= index < len(coordinates)
                           for index in way_points)
                    or way_points[0] != 0 or way_points[-1] != len(coordinates) - 1
                    or any(a > b for a, b in zip(way_points, way_points[1:]))):
                raise ValueError("Invalid stop order.")
            if any(_distance_meters(coordinates[index], stop) > MAX_SNAP_DISTANCE_METERS
                   for index, stop in zip(way_points, requested)):
                raise ValueError("Route waypoints do not match the requested stops.")
            way_points = tuple(way_points)
        return RouteGeometry(
            tuple(coordinates), "HeiGIT / openrouteservice",
            "road" if profile == "driving-car" else "walking",
            distance / 1000, duration / 60,
            profile=profile, way_points=way_points,
        )


@lru_cache(maxsize=1)
def default_route_provider() -> HeiGITRouteProvider:
    """Share successful route caching across Streamlit reruns and services."""
    return HeiGITRouteProvider()


get_default_route_provider = default_route_provider
