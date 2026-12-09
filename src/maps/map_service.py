"""Database destinations and Folium maps with live HeiGIT route geometry.

Failed routes and mountain treks retain a clearly labeled destination outline,
without inventing road distances, travel times, or road-accessible locations.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from html import escape
import math
from numbers import Real
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import folium

from database.database import DEFAULT_DATABASE_PATH, list_destinations
from src.maps.providers import (
    HeiGITRouteProvider,
    OutlineRouteProvider,
    ROAD_ROUTING_UNAVAILABLE,
    ROUTING_UNAVAILABLE_MESSAGE,
    RouteGeometry,
    RoutePoint,
    RouteProvider,
    RouteProviderError,
    get_default_route_provider,
)
from src.travel_planning import resolve_destination

OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
MAX_ROUTE_STOPS = 12
MAX_ROUTE_SNAP_KM = 1.0
TREKKING_ACCESS_NOTICE = (
    "Road access is only available to the nearest road-accessible point. "
    "The trekking destination requires travel on foot; no road-access point "
    "or driving distance has been assumed."
)


def _html_text(value: Any) -> str:
    """Escape HTML and JavaScript template-literal characters used by Folium."""
    return (
        escape(str(value), quote=True)
        .replace("\\", "&#92;")
        .replace("`", "&#96;")
        .replace("$", "&#36;")
    )


class MapDataError(RuntimeError):
    """The destination database cannot be used for maps."""


def _number(value: Any, lower: float, upper: float, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not lower <= value <= upper
    ):
        raise ValueError(f"{label} must be a number between {lower:g} and {upper:g}.")
    return float(value)


def _coordinates(latitude: Any, longitude: Any) -> tuple[float, float]:
    return (
        _number(latitude, 26, 31, "Latitude"),
        _number(longitude, 80, 89, "Longitude"),
    )


def distance_km(first: Sequence[float], second: Sequence[float]) -> float:
    """Great-circle distance in km, using the mean Earth radius (not road distance)."""
    lat1, lon1 = map(math.radians, _coordinates(*first))
    lat2, lon2 = map(math.radians, _coordinates(*second))
    term = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, term))))


def _point(row: Mapping, role: str = "attraction") -> RoutePoint:
    latitude, longitude = _coordinates(row["latitude"], row["longitude"])
    return RoutePoint(row["name"], latitude, longitude, row["destination_id"], role)


def _is_trekking_destination(row: Mapping[str, Any]) -> bool:
    """Use catalog type/activity data, including remote multi-day hiking trips."""
    activities = {tag.strip().casefold() for tag in row["activities"].split(";")}
    return (
        row["category"].casefold() == "trekking"
        or "trekking" in activities
        or ("hiking" in activities and row["recommended_days"] > 1)
    )


class MapService:
    def __init__(
        self,
        db_path: str | Path = DEFAULT_DATABASE_PATH,
        *,
        route_provider: RouteProvider | None = None,
    ):
        path = Path(db_path).expanduser().resolve()
        if not path.is_file():
            raise MapDataError(
                "The destination database is missing. Initialize it with python -m database.database."
            )
        try:
            records = list_destinations(path)
            if not records:
                raise MapDataError(
                    "The destination database is empty. Import the destination catalog first."
                )
            for row in records:
                _coordinates(row["latitude"], row["longitude"])
        except (sqlite3.Error, OSError, ValueError, KeyError):
            raise MapDataError(
                "The destination database could not be read. Check its schema and coordinates."
            ) from None
        self._catalog = tuple(records)
        self._provider = (
            route_provider if route_provider is not None else get_default_route_provider()
        )

    @property
    def destinations(self) -> list[dict]:
        return deepcopy(list(self._catalog))

    def resolve(self, destination: Any) -> dict:
        """Resolve recommendation dictionaries and aliases against SQLite data."""
        return resolve_destination(destination, self._catalog)

    def nearby_attractions(
        self, destination: Any, *, radius_km: float = 25, limit: int = 20
    ) -> list[dict]:
        radius = _number(radius_km, 1, 100, "Search radius")
        if type(limit) is not int or not 1 <= limit <= 60:
            raise ValueError("Nearby place limit must be an integer from 1 to 60.")
        place = self.resolve(destination)
        center = (place["latitude"], place["longitude"])
        nearby = []
        for row in self._catalog:
            if row["destination_id"] == place["destination_id"]:
                continue
            distance = distance_km(center, (row["latitude"], row["longitude"]))
            if distance <= radius:
                nearby.append({**row, "distance_km": distance})
        return sorted(
            nearby, key=lambda item: (item["distance_km"], item["destination_id"])
        )[:limit]

    def suggested_stops(self, destination: Any, *, radius_km: float = 25) -> list[int]:
        place = self.resolve(destination)
        nearby = self.nearby_attractions(place, radius_km=radius_km, limit=60)
        by_name = {row["name"]: row for row in nearby}
        if place["name"] == "Pokhara Lakeside":
            # Only order existing records; all locations still come from SQLite.
            return [
                by_name[name]["destination_id"]
                for name in ("Phewa Lake", "Sarangkot", "World Peace Pagoda")
                if name in by_name
            ]
        if _is_trekking_destination(place):
            return []  # Geographic proximity alone does not define a mountain trek.
        return [
            row["destination_id"]
            for row in nearby
            if row["recommended_days"] == 1
            and row["difficulty"] != "challenging"
            and not _is_trekking_destination(row)
        ][:3]

    def plan_route(
        self,
        destination: Any,
        *,
        stop_ids: Sequence[int] | None = None,
        start: Mapping[str, Any] | None = None,
        radius_km: float = 25,
        refresh: bool = False,
    ) -> dict:
        """Route the supplied stop order; an empty list means destination only.

        Optional start = {name, latitude, longitude}, explicitly entered by the
        traveler. It replaces the destination center as the route starting point.
        The destination marker remains visible independently of the stop list.
        """
        place = self.resolve(destination)
        nearby = self.nearby_attractions(place, radius_km=radius_km, limit=60)
        by_id = {row["destination_id"]: row for row in nearby}
        selected = (
            self.suggested_stops(place, radius_km=radius_km)
            if stop_ids is None
            else stop_ids
        )
        if not isinstance(selected, (list, tuple)) or len(selected) > MAX_ROUTE_STOPS:
            raise ValueError(f"Choose a list of up to {MAX_ROUTE_STOPS} nearby stops.")
        if any(
            type(identifier) is not int or identifier not in by_id
            for identifier in selected
        ):
            raise ValueError(
                "Choose stops from the nearby places for this destination and search radius."
            )
        if len(set(selected)) != len(selected):
            raise ValueError("Each attraction can appear only once in a route.")
        if start is not None:
            if not isinstance(start, Mapping):
                raise ValueError(
                    "A starting point needs a name, latitude, and longitude."
                )
            name = start.get("name")
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
                raise ValueError("Name your starting point using 1 to 100 characters.")
            latitude, longitude = _coordinates(
                start.get("latitude"), start.get("longitude")
            )
            first = RoutePoint(name.strip(), latitude, longitude, role="start")
        else:
            first = _point(place, "destination")
        points = (first, *(_point(by_id[identifier]) for identifier in selected))
        if start is not None and not selected:
            points += (_point(place, "destination"),)
        trekking = any(
            _is_trekking_destination(row)
            for row in (place, *(by_id[identifier] for identifier in selected))
        )
        profile = getattr(self._provider, "profile", "driving-car")
        if trekking and profile != "foot-walking":
            # The catalog has no verified trailheads. Sending a summit/base camp
            # to a driving API can silently snap it to a distant road instead.
            geometry = self._outline(points, profile, TREKKING_ACCESS_NOTICE)
        elif len(points) < 2:
            geometry = self._outline(points, profile)
        else:
            try:
                geometry = (
                    self._provider.route(points, refresh=True)
                    if refresh and isinstance(self._provider, HeiGITRouteProvider)
                    else self._provider.route(points)
                )
                self._validate_geometry(geometry, points)
                if trekking and geometry.kind == "road":
                    geometry = self._outline(points, profile, TREKKING_ACCESS_NOTICE)
            except RouteProviderError as error:
                geometry = self._outline(points, profile, error.friendly_message)
            except Exception:
                # A malformed third-party result must not crash Streamlit or
                # leak its response body, request headers, or API credentials.
                geometry = self._outline(points, profile, ROUTING_UNAVAILABLE_MESSAGE)
        legs = [
            {
                "from": a.name,
                "to": b.name,
                "straight_line_km": round(distance_km(a.coordinates, b.coordinates), 2),
            }
            for a, b in zip(points, points[1:])
        ]
        return {
            "destination": place,
            "nearby_attractions": nearby,
            "radius_km": radius_km,
            "points": [asdict(point) for point in points],
            "route": asdict(geometry),
            "routing_notice": (
                ROAD_ROUTING_UNAVAILABLE
                if geometry.kind == "outline" and len(points) > 1
                else None
            ),
            "routing_detail": geometry.fallback_message,
            "trekking_notice": TREKKING_ACCESS_NOTICE if trekking else None,
            "legs": legs,
            "straight_line_total_km": round(
                sum(
                    distance_km(a.coordinates, b.coordinates)
                    for a, b in zip(points, points[1:])
                ),
                2,
            ),
        }

    @staticmethod
    def _outline(
        points: tuple[RoutePoint, ...], profile: str, detail: str | None = None
    ) -> RouteGeometry:
        return replace(
            OutlineRouteProvider().route(points),
            profile=profile,
            fallback_message=detail,
        )

    @staticmethod
    def _validate_geometry(
        geometry: RouteGeometry, points: tuple[RoutePoint, ...]
    ) -> None:
        if not isinstance(geometry, RouteGeometry) or geometry.kind not in {
            "outline",
            "road",
            "walking",
        }:
            raise ValueError("The routing provider returned an unsupported route.")
        if not geometry.coordinates or len(geometry.coordinates) > 100_000:
            raise ValueError("The routing provider returned an invalid path.")
        for coordinate in geometry.coordinates:
            _coordinates(*coordinate)
        if (
            distance_km(geometry.coordinates[0], points[0].coordinates)
            > MAX_ROUTE_SNAP_KM
            or distance_km(geometry.coordinates[-1], points[-1].coordinates)
            > MAX_ROUTE_SNAP_KM
        ):
            raise ValueError(
                "The routing provider returned a path with mismatched endpoints."
            )
        for value in (geometry.distance_km, geometry.duration_minutes):
            if value is not None:
                _number(value, 0, 1_000_000, "Route distance/duration")
        if geometry.kind == "outline" and (
            geometry.distance_km is not None or geometry.duration_minutes is not None
        ):
            raise ValueError("An outline cannot supply road distance or travel time.")
        if geometry.kind != "outline":
            if (
                len(geometry.coordinates) < 2
                or geometry.distance_km is None
                or geometry.duration_minutes is None
            ):
                raise ValueError("A travel route needs its actual path, distance, and time.")
            if geometry.way_points is not None:
                indexes = geometry.way_points
                if (
                    len(indexes) != len(points)
                    or any(
                        type(index) is not int or not 0 <= index < len(geometry.coordinates)
                        for index in indexes
                    )
                    or any(first > second for first, second in zip(indexes, indexes[1:]))
                    or indexes[0] != 0
                    or indexes[-1] != len(geometry.coordinates) - 1
                ):
                    raise ValueError("The routing provider returned a different stop order.")
                for point, index in zip(points, indexes):
                    if (
                        distance_km(geometry.coordinates[index], point.coordinates)
                        > MAX_ROUTE_SNAP_KM
                    ):
                        raise ValueError("The routing provider did not reach a requested stop.")

    def create_map(
        self,
        plan: Mapping[str, Any],
        *,
        tile_url: str = OSM_TILES,
        tile_attribution: str = OSM_ATTRIBUTION,
    ) -> folium.Map:
        """Render a service-generated plan; tile/provider settings are server-owned."""
        place = plan["destination"]
        center = [place["latitude"], place["longitude"]]
        map_view = folium.Map(
            location=center,
            zoom_start=13,
            tiles=None,
            control_scale=True,
            scroll_wheel_zoom=False,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles=tile_url, attr=tile_attribution, name="OpenStreetMap", max_zoom=19
        ).add_to(map_view)
        stops_layer = folium.FeatureGroup(
            name="Your route", overlay=True, control=True
        ).add_to(map_view)
        nearby_layer = folium.FeatureGroup(
            name="Nearby places", overlay=True, control=True
        ).add_to(map_view)
        route_ids = {point["destination_id"] for point in plan["points"]}
        bounds = [center]

        def popup(name, latitude, longitude, detail=""):
            # Folium embeds HTML inside JS template literals. Escape backticks and
            # ${...} as well as HTML, so a custom hotel name remains plain text.
            return folium.Popup(
                f"<strong>{_html_text(name)}</strong><br>{latitude:.5f}, {longitude:.5f}<br>{_html_text(detail)}",
                max_width=270,
            )

        if place["destination_id"] not in route_ids:
            folium.Marker(
                center,
                tooltip=_html_text(place["name"]),
                popup=popup(place["name"], *center, "Destination"),
                icon=folium.Icon(color="darkgreen", icon="flag"),
            ).add_to(stops_layer)
        for index, point in enumerate(plan["points"], 1):
            location = [point["latitude"], point["longitude"]]
            bounds.append(location)
            marker_html = (
                f'<div style="background:#244e42;color:white;width:30px;height:30px;border:2px solid white;'
                f'border-radius:50%;display:grid;place-items:center;font:600 13px system-ui;box-shadow:0 2px 7px #0003">{index}</div>'
            )
            folium.Marker(
                location,
                tooltip=_html_text(f"{index}. {point['name']}"),
                popup=popup(
                    point["name"],
                    *location,
                    "Your starting point" if point["role"] == "start" else "Route stop",
                ),
                icon=folium.DivIcon(
                    html=marker_html, icon_size=(30, 30), icon_anchor=(15, 15)
                ),
            ).add_to(stops_layer)
        for attraction in plan["nearby_attractions"]:
            if attraction["destination_id"] in route_ids:
                continue
            location = [attraction["latitude"], attraction["longitude"]]
            folium.CircleMarker(
                location,
                radius=6,
                color="#927246",
                weight=2,
                fill=True,
                fill_color="#eee2c9",
                fill_opacity=1,
                tooltip=_html_text(attraction["name"]),
                popup=popup(
                    attraction["name"],
                    *location,
                    f"{attraction['distance_km']:.1f} km straight-line from destination",
                ),
            ).add_to(nearby_layer)
        coordinates = plan["route"]["coordinates"]
        if len(coordinates) > 1:
            folium.PolyLine(
                coordinates,
                color="#244e42",
                weight=3,
                opacity=0.8,
                dash_array="7 9" if plan["route"]["kind"] == "outline" else None,
                tooltip=(
                    "Stop order · straight-line connections"
                    if plan["route"]["kind"] == "outline"
                    else "Travel route"
                ),
            ).add_to(stops_layer)
            bounds.extend(coordinates)
        if len({tuple(location) for location in bounds}) > 1:
            map_view.fit_bounds(bounds, padding=(40, 40), max_zoom=14)
        folium.LayerControl(collapsed=True).add_to(map_view)
        return map_view


def create_destination_map(
    destination: Any, *, db_path: str | Path = DEFAULT_DATABASE_PATH, **route_options
) -> folium.Map:
    """Convenience API for a recommended destination or a catalog name/ID."""
    service = MapService(db_path)
    return service.create_map(service.plan_route(destination, **route_options))
