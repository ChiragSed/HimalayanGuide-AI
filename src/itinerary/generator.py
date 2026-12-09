"""Generate deterministic destination plans from the catalog and travel pace."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

from database.database import DEFAULT_DESTINATIONS_PATH
from src.travel_planning import TripRequest, prepare_trip

CATEGORY_FOCUS = {
    "Adventure": ("rafting", "bungee jumping", "hiking", "sunrise viewing"),
    "Culture": ("heritage walk", "architecture", "museum visit", "craft shopping"),
    "Family": ("boating", "garden walk", "picnic", "tea garden walk"),
    "Luxury": ("resort stay", "food tasting", "lake walk"),
    "Nature": ("lake walk", "forest walk", "hiking", "photography"),
    "Religious": ("pilgrimage", "monastery visit", "cave visit", "heritage walk"),
    "Trekking": ("trekking", "mountain viewing", "forest walk"),
    "Wildlife": ("guided safari", "birdwatching", "nature walk"),
}


def _day(
    number: int,
    title: str,
    activities: list[str],
    tags: list[str],
    *,
    flexible: bool = False,
) -> dict[str, Any]:
    return {
        "day": number,
        "title": title,
        "activities": activities,
        "activity_tags": list(dict.fromkeys(tags)),
        "is_flexible": flexible,
    }


def _pokhara_days(trip: TripRequest) -> list[dict[str, Any]]:
    """Use an explicit local cluster, never infer proximity from province alone."""
    by_name = {row["name"]: row for row in trip.catalog}
    stops = [
        ("Phewa Lake", "Phewa Lake and lakeside walk", "lake walk"),
        ("World Peace Pagoda", "World Peace Pagoda visit", "pilgrimage"),
        ("Sarangkot", "Sarangkot sunrise", "sunrise viewing"),
        ("Sarangkot", "Adventure activities: hiking around Sarangkot", "hiking"),
        ("Pokhara Lakeside", "Local sightseeing around Pokhara Lakeside", "lake walk"),
        ("Pokhara Lakeside", "Food experience in Lakeside", "food tasting"),
    ]
    if trip.style.name in {"relaxed", "family", "luxury"}:
        stops = [stops[0], stops[2], stops[5], stops[1], stops[4]]
    if trip.style.name == "family":
        stops[0] = ("Phewa Lake", "Boating on Phewa Lake", "boating")
    elif trip.style.name == "luxury":
        stops.insert(
            0, ("Pokhara Lakeside", "Relax at a lakeside resort", "resort stay")
        )
    # Only schedule activities still supported if an alternate catalog is used.
    stops = [
        stop
        for stop in stops
        if stop[0] in by_name and stop[2] in by_name[stop[0]]["activities"].split(";")
    ]
    days = []
    slots = min(trip.style.daily_slots, 2)
    for index in range(trip.duration):
        selections = stops[index * slots : (index + 1) * slots]
        if selections:
            titles = [stop[1] for stop in selections]
            tags = [stop[2] for stop in selections]
            if trip.style.daily_slots == 3:
                extras = {
                    "Phewa Lake": ("Boating on Phewa Lake", "boating"),
                    "Sarangkot": ("Photography at Sarangkot", "photography"),
                    "Pokhara Lakeside": ("Evening lakeside walk", "lake walk"),
                }
                for location, _, _ in selections:
                    extra = extras.get(location)
                    if extra and extra[1] in by_name[location]["activities"].split(";"):
                        titles.append(extra[0])
                        tags.append(extra[1])
                        break
            days.append(_day(index + 1, "Pokhara highlights", titles, tags))
        else:
            days.append(
                _day(
                    index + 1,
                    "Flexible day",
                    ["Rest or choose an additional local outing in Pokhara"],
                    [],
                    flexible=True,
                )
            )
    return days


def _route_days(trip: TripRequest) -> list[dict[str, Any]]:
    """Reserve the complete route block; no invented trail stages or altitude advice.

    The catalog lacks route stages, overnight stops, and acclimatization data.
    These are explicitly unassigned route days for a local guide to detail.
    Travel pace never shortens the catalog allowance.
    """
    row = trip.destination
    tags = row["activities"].split(";")
    route_days = row["recommended_days"]
    primary = next(
        (tag for tag in ("trekking", "hiking", "pilgrimage") if tag in tags), tags[0]
    )
    secondary = [tag for tag in tags if tag != primary]
    days = []
    for number in range(1, route_days + 1):
        activities = [
            f"{primary.capitalize()} or a scheduled rest day, following the guide's plan for {row['name']}"
        ]
        selected_tags = [primary]
        for offset in range(min(trip.style.daily_slots - 1, len(secondary))):
            tag = secondary[(number - 1 + offset) % len(secondary)]
            activities.append(f"Optional {tag} where the day's route permits")
            selected_tags.append(tag)
        days.append(_day(number, "Route day to be detailed", activities, selected_tags))
    if row["name"] == "Ghorepani and Poon Hill" and route_days >= 5:
        # Original short descriptions of the operator's five-day loop. The
        # source and scope are recorded in the itinerary README.
        stages = [
            (
                "Nayapul to Tikhe Dhunga",
                ["Begin the trek at Nayapul and continue to Tikhe Dhunga"],
                ["trekking"],
            ),
            (
                "Continue to Ghorepani",
                ["Follow the uphill trail from Tikhe Dhunga to Ghorepani"],
                ["trekking", "forest walk"],
            ),
            (
                "Poon Hill and Tadapani",
                ["Visit Poon Hill for sunrise", "Continue to Tadapani"],
                ["trekking", "sunrise viewing"],
            ),
            (
                "Walk to Ghandruk",
                ["Continue through the forest to Ghandruk"],
                ["trekking", "forest walk"],
            ),
            (
                "Return to Nayapul",
                ["Complete the loop from Ghandruk to Nayapul"],
                ["trekking"],
            ),
        ]
        days[:5] = [
            _day(index, title, activities, activity_tags)
            for index, (title, activities, activity_tags) in enumerate(stages, 1)
        ]
    for number in range(route_days + 1, trip.duration + 1):
        days.append(
            _day(
                number,
                "Flexible reserve day",
                ["Rest or retain this day for changes to the route plan"],
                [],
                flexible=True,
            )
        )
    return days


def _catalog_days(trip: TripRequest) -> list[dict[str, Any]]:
    row = trip.destination
    preferred = (*trip.style.preferred_activities, *CATEGORY_FOCUS[row["category"]])
    priority = {activity: preferred.index(activity) for activity in set(preferred)}
    activities = sorted(
        row["activities"].split(";"),
        key=lambda activity: (priority.get(activity, len(preferred)), activity),
    )
    # Spread activities across the recommended stay instead of exhausting all
    # choices on day one. Extra requested days remain flexible once choices end.
    spread_days = max(
        row["recommended_days"], math.ceil(len(activities) / trip.style.daily_slots)
    )
    active_days = min(trip.duration, spread_days, len(activities))
    groups: list[list[str]] = [[] for _ in range(active_days)]
    remaining = list(activities)
    for group in groups:
        group.append(remaining.pop(0))
    for group in groups:
        while remaining and len(group) < trip.style.daily_slots:
            group.append(remaining.pop(0))
    days = []
    for index in range(trip.duration):
        group = groups[index] if index < len(groups) else []
        if group:
            labels = [f"{activity.capitalize()} at {row['name']}" for activity in group]
            days.append(
                _day(index + 1, f"{row['category']} experiences", labels, group)
            )
        else:
            days.append(
                _day(
                    index + 1,
                    "Flexible day",
                    [
                        f"Rest or arrange an additional local experience around {row['name']}"
                    ],
                    [],
                    flexible=True,
                )
            )
    return days


def build_itinerary(trip: TripRequest) -> dict[str, Any]:
    """Build a plan from a validated trip; also reused by the budget calculator."""
    row = trip.destination
    notes = [
        "Duration counts days in the destination area, or the catalog's return route from its usual trailhead. "
        "Access travel from your origin needs additional time."
    ]
    if trip.is_route:
        days = _route_days(trip)
        plan_type = "route_outline"
        if row["name"] == "Ghorepani and Poon Hill" and row["recommended_days"] >= 5:
            plan_type = "trek_template"
            notes.append(
                "The Poon Hill loop is an indicative operator-based template; confirm trail conditions and overnight stops locally."
            )
            notes.append(
                "Template reference: https://www.magicalnepal.com/travel-guide/poon-hill/ghorepani-poonhill-trek-5-days-itinerary/"
            )
        else:
            notes.append(
                "The catalog has no verified daily route stages. These reserved days require a local guide's route plan, "
                "including return travel, overnight stops, and acclimatization where applicable."
            )
    elif row["name"] == "Pokhara Lakeside":
        days = _pokhara_days(trip)
        plan_type = "local_itinerary"
    else:
        days = _catalog_days(trip)
        plan_type = "catalog_activity_plan"
    if trip.duration < row["recommended_days"]:
        notes.append(
            f"This is a highlights visit; the catalog recommends {row['recommended_days']} days for a fuller stay."
        )
    if any(day["is_flexible"] for day in days):
        notes.append(
            "Flexible days have no preselected paid activities; choose extras locally or keep the time free."
        )
    if trip.style.pace == "relaxed" and not trip.is_route:
        notes.append(
            "One main activity per day leaves time for breaks; some catalog activities may be omitted."
        )
    return {
        "destination_id": row["destination_id"],
        "destination": row["name"],
        "category": row["category"],
        "duration": trip.duration,
        "recommended_duration": row["recommended_days"],
        "travel_style": trip.style.name,
        "pace": trip.style.pace,
        "plan_type": plan_type,
        "days": days,
        "notes": notes,
    }


def generate_itinerary(
    destination: str | int | Mapping[str, Any],
    duration: int | str,
    travel_style: str = "balanced",
    *,
    destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
) -> dict[str, Any]:
    """Return a JSON-ready day-by-day plan for a catalog destination.

    Accepts a name (including Pokhara), ID, catalog row, or recommendation result.
    Mountain routes cannot be shortened below their catalog duration.
    """
    return build_itinerary(
        prepare_trip(
            destination, duration, travel_style, destinations_path=destinations_path
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Nepal destination itinerary."
    )
    parser.add_argument("--destination", default="Pokhara")
    parser.add_argument("--duration", default="3")
    parser.add_argument("--travel-style", default="balanced")
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                generate_itinerary(args.destination, args.duration, args.travel_style),
                indent=2,
            )
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Itinerary failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
