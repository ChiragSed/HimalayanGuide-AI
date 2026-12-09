"""Shared catalog lookup and validation for itinerary and budget planning."""

from __future__ import annotations

import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Any, Mapping

from database.database import DEFAULT_DESTINATIONS_PATH, load_destinations

DESTINATION_ALIASES = {
    "pokhara": "pokhara lakeside",
    "chitwan": "chitwan national park",
    "bardia": "bardiya national park",
    "bardiya": "bardiya national park",
    "kathmandu": "kathmandu durbar square",
    "poon hill": "ghorepani and poon hill",
}


@dataclass(frozen=True)
class TravelStyle:
    name: str
    pace: str
    comfort: str
    preferred_activities: tuple[str, ...] = ()

    @property
    def daily_slots(self) -> int:
        return {"relaxed": 1, "balanced": 2, "active": 3}[self.pace]


STYLES = {
    "balanced": TravelStyle("balanced", "balanced", "standard"),
    "relaxed": TravelStyle("relaxed", "relaxed", "standard"),
    "active": TravelStyle(
        "active", "active", "standard", ("hiking", "trekking", "rafting")
    ),
    "adventure": TravelStyle(
        "adventure",
        "active",
        "standard",
        ("rafting", "bungee jumping", "hiking", "boating"),
    ),
    "trekking": TravelStyle(
        "trekking", "active", "standard", ("trekking", "hiking", "mountain viewing")
    ),
    "family": TravelStyle(
        "family",
        "relaxed",
        "standard",
        ("boating", "garden walk", "picnic", "birdwatching"),
    ),
    "budget": TravelStyle("budget", "balanced", "budget"),
    "luxury": TravelStyle(
        "luxury",
        "relaxed",
        "luxury",
        ("resort stay", "food tasting", "viewpoint visit"),
    ),
}


@dataclass(frozen=True)
class TripRequest:
    destination: dict[str, Any]
    duration: int
    style: TravelStyle
    catalog: tuple[dict[str, Any], ...]

    @property
    def is_route(self) -> bool:
        """Multi-day mountain excursions need their full catalog allowance."""
        row = self.destination
        return (
            row["category"] == "Trekking"
            or "trekking" in row["activities"].split(";")
            or (row["difficulty"] == "challenging" and row["recommended_days"] >= 4)
            or row["name"] in {"Rara Lake", "Khaptad National Park"}
        )


def normalize_duration(duration: int | str) -> int:
    if isinstance(duration, bool):
        raise ValueError("duration must be a whole number of days from 1 to 90")
    if isinstance(duration, Integral):
        days = int(duration)
    elif isinstance(duration, str) and re.fullmatch(
        r"\s*\d+(?:\s+days?)?\s*", duration, re.IGNORECASE
    ):
        days = int(duration.strip().split()[0])
    else:
        raise ValueError("duration must be an integer or a string such as '3 days'")
    if not 1 <= days <= 90:
        raise ValueError("duration must be between 1 and 90 days")
    return days


def normalize_travel_style(travel_style: str) -> TravelStyle:
    if not isinstance(travel_style, str):
        raise ValueError("travel_style must be a string")
    key = travel_style.strip().casefold()
    key = {"relaxing": "relaxed", "standard": "balanced"}.get(key, key)
    if key not in STYLES:
        raise ValueError(
            f"Unknown travel_style {travel_style!r}; use {', '.join(STYLES)}"
        )
    return STYLES[key]


def resolve_destination(
    destination: str | int | Mapping[str, Any], catalog: tuple[dict[str, Any], ...]
) -> dict[str, Any]:
    """Resolve names, IDs, catalog rows, or Phase 4 recommendation dictionaries.

    Catalog values remain authoritative; caller-supplied cost/activity fields
    cannot replace them. If several identifiers are given, they must agree.
    """
    if isinstance(destination, Mapping):
        identifiers = [
            destination[key]
            for key in ("destination_id", "name", "destination")
            if key in destination
        ]
        if not identifiers:
            raise ValueError(
                "destination needs a destination_id, name, or destination field"
            )
        if any(
            isinstance(identifier, bool) or not isinstance(identifier, (str, Integral))
            for identifier in identifiers
        ):
            raise ValueError("Destination identifiers must be names or integer IDs")
        resolved = [
            resolve_destination(identifier, catalog) for identifier in identifiers
        ]
        if len({row["destination_id"] for row in resolved}) != 1:
            raise ValueError(
                "Destination name and ID identify different catalog entries"
            )
        return dict(resolved[0])
    if isinstance(destination, bool) or not isinstance(destination, (str, Integral)):
        raise ValueError(
            "destination must be a catalog name, ID, or recommendation dictionary"
        )
    key = " ".join(str(destination).strip().casefold().split())
    key = DESTINATION_ALIASES.get(key, key)
    matches = [
        row
        for row in catalog
        if str(row["destination_id"]) == key or row["name"].casefold() == key
    ]
    if len(matches) != 1:
        raise ValueError(f"Unknown or ambiguous destination: {destination!r}")
    return dict(matches[0])


def prepare_trip(
    destination: str | int | Mapping[str, Any],
    duration: int | str,
    travel_style: str,
    *,
    destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
) -> TripRequest:
    days = normalize_duration(duration)
    style = normalize_travel_style(travel_style)
    catalog = tuple(load_destinations(destinations_path))
    trip = TripRequest(resolve_destination(destination, catalog), days, style, catalog)
    if trip.is_route and days < trip.destination["recommended_days"]:
        raise ValueError(
            f"{trip.destination['name']} needs at least {trip.destination['recommended_days']} days "
            "under the catalog's route allowance; choose a longer duration or a shorter destination"
        )
    return trip
