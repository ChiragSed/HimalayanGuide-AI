"""Estimate transportation, accommodation, food, and planned activities in NPR."""

from __future__ import annotations

import argparse
import json
from decimal import Decimal, ROUND_HALF_UP
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

from database.database import DEFAULT_DESTINATIONS_PATH
from src.budget.rates import (
    ACCESS_ALLOWANCES,
    ACTIVITY_ALLOWANCES,
    FOOD_PER_DAY,
    LOCAL_TRANSPORT_PER_DAY,
    PRIVATE_ROUTE_GUIDE_PER_DAY,
    RATES_REVIEWED_ON,
    RATE_VERSION,
    ROOM_PER_NIGHT,
    ROUTE_PERMIT_ALLOWANCE,
    SIGHTSEEING_PER_DAY,
    SOURCES,
    TREK_ROOM_PER_NIGHT,
)
from src.itinerary.generator import build_itinerary
from src.travel_planning import prepare_trip

COST_CATEGORIES = ("transportation", "accommodation", "food", "activities")


def _rounded(value: Decimal | int) -> int:
    return int(Decimal(value).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _transport_override(value: Real | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("access_transport_npr must be a nonnegative number")
    amount = Decimal(str(value))
    if not amount.is_finite() or not 0 <= amount <= 1_000_000_000:
        raise ValueError(
            "access_transport_npr must be finite and between 0 and 1,000,000,000"
        )
    return _rounded(amount)


def calculate_budget(
    destination: str | int | Mapping[str, Any],
    duration: int | str,
    travel_style: str = "balanced",
    *,
    destinations_path: str | Path = DEFAULT_DESTINATIONS_PATH,
    include_access_transport: bool = True,
    access_transport_npr: Real | None = None,
) -> dict[str, Any]:
    """Return an itemized per-person estimate for one Nepali adult.

    Duration counts destination/route days and duration-1 nights. Return access
    from Kathmandu is included by default; food/lodging during access journeys
    is excluded. Optional access_transport_npr replaces that return allowance
    with the caller's quote. False include_access_transport estimates local costs.
    """
    if not isinstance(include_access_transport, bool):
        raise ValueError("include_access_transport must be a boolean")
    override = _transport_override(access_transport_npr)
    if override is not None and not include_access_transport:
        raise ValueError(
            "An access transport quote requires include_access_transport=True"
        )
    trip = prepare_trip(
        destination, duration, travel_style, destinations_path=destinations_path
    )
    row, days, comfort = trip.destination, trip.duration, trip.style.comfort
    plan = build_itinerary(trip)
    nights = days - 1
    line_items: list[dict[str, Any]] = []

    def add(
        category: str, description: str, quantity: int, unit: str, rate: int
    ) -> None:
        line_items.append(
            {
                "category": category,
                "description": description,
                "quantity": quantity,
                "unit": unit,
                "unit_cost_npr": rate,
                "amount_npr": quantity * rate,
            }
        )

    notes = [
        "Per person, for one Nepali adult; admission and flight prices for other nationalities can differ.",
        f"{days} destination/route days and {nights} nights. Access travel days are additional.",
        "Accommodation assumes one basic private room per person, or a simple lodge room on a mountain route.",
        "Food includes ordinary meals and nonalcoholic drinks; breakfast is not also bundled into the room allowance.",
        "Amounts are editable planning allowances, not live quotes or reservations.",
    ]
    if include_access_transport:
        if override is not None:
            access, mode = override, "caller-supplied return access transport quote"
        elif row["name"] in ACCESS_ALLOWANCES:
            access, mode = ACCESS_ALLOWANCES[row["name"]]
        else:
            raise ValueError(
                f"No Kathmandu access estimate for {row['name']}; provide access_transport_npr "
                "or set include_access_transport=False"
            )
        add("transportation", mode, 1, "return journey", access)
        notes.append(
            "Transportation uses your supplied return access quote."
            if override is not None
            else "Transportation includes a return access allowance from Kathmandu. Remote access costs need an operator quote."
        )
    else:
        notes.append(
            "Transportation covers local travel only; access from your origin is excluded."
        )

    # Walking routes already include trailhead access above; do not charge a taxi
    # allowance for every trekking day. Comfort cannot manufacture resort rooms.
    local_rate = 0 if trip.is_route else LOCAL_TRANSPORT_PER_DAY[comfort]
    add("transportation", "Local transport allowance", days, "day", local_rate)
    if trip.is_route:
        room_rate = TREK_ROOM_PER_NIGHT[comfort]
        food_factor = Decimal("2") if row["cost_level"] == "high" else Decimal("1.5")
        food_rate = _rounded(Decimal(FOOD_PER_DAY[comfort]) * food_factor)
        route_days = row["recommended_days"]
        add(
            "activities",
            "Private local guide allowance for the reserved route block",
            route_days,
            "day",
            PRIVATE_ROUTE_GUIDE_PER_DAY,
        )
        add(
            "activities",
            "Route entry and permit allowance",
            1,
            "route",
            ROUTE_PERMIT_ALLOWANCE,
        )
        notes.append(
            "Mountain routes include a private guide allowance and higher food costs. Lodge upgrades depend on availability."
        )
        notes.append(
            "The route and permit allowance must be confirmed locally; porter hire and equipment rental are excluded."
        )
    else:
        factor = {
            "low": Decimal("0.9"),
            "medium": Decimal("1"),
            "high": Decimal("1.25"),
        }[row["cost_level"]]
        room_rate = _rounded(Decimal(ROOM_PER_NIGHT[comfort]) * factor)
        food_rate = FOOD_PER_DAY[comfort]
        planned_days = sum(bool(day["activity_tags"]) for day in plan["days"])
        add(
            "activities",
            "Sightseeing and admission allowance",
            planned_days,
            "planned day",
            SIGHTSEEING_PER_DAY[row["category"]],
        )
        planned_tags = {tag for day in plan["days"] for tag in day["activity_tags"]}
        for tag in sorted(planned_tags & ACTIVITY_ALLOWANCES.keys()):
            add(
                "activities",
                f"One {tag} session allowance",
                1,
                "session",
                ACTIVITY_ALLOWANCES[tag],
            )
        notes.append(
            "Activity charges follow the generated plan, with one session of each listed paid activity per stay."
        )
        notes.append(
            "Extra activities on flexible days are excluded. Operator packages may bundle costs; compare the itemization before booking."
        )
    add("accommodation", "Accommodation allowance", nights, "night", room_rate)
    add("food", "Meals and drinks allowance", days, "day", food_rate)
    notes.append(
        "International travel, insurance, shopping, alcohol, and meals or lodging during access journeys are excluded."
    )
    subtotals = {
        category: sum(
            item["amount_npr"] for item in line_items if item["category"] == category
        )
        for category in COST_CATEGORIES
    }
    total = sum(subtotals.values())
    return {
        "destination_id": row["destination_id"],
        "destination": row["name"],
        "duration": days,
        "nights": nights,
        "travel_style": trip.style.name,
        "currency": "NPR",
        "basis": "per_person_nepali_adult",
        "origin": (
            "Kathmandu" if include_access_transport and override is None else None
        ),
        **subtotals,
        "total": total,
        "estimated_range": {
            "low": _rounded(Decimal(total) * Decimal("0.8")),
            "high": _rounded(Decimal(total) * Decimal("1.3")),
        },
        "range_basis": "Illustrative 80%-130% planning range, not a statistical confidence interval or price guarantee",
        "line_items": line_items,
        "assumptions": notes,
        "rate_version": RATE_VERSION,
        "rates_reviewed_on": RATES_REVIEWED_ON,
        "sources": dict(SOURCES),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Estimate a Nepal destination budget in NPR per person."
    )
    parser.add_argument("--destination", default="Pokhara")
    parser.add_argument("--duration", default="5")
    parser.add_argument("--travel-style", default="balanced")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Exclude return access travel from Kathmandu",
    )
    parser.add_argument(
        "--access-transport-npr",
        type=float,
        help="Replace the return access allowance with your quote",
    )
    args = parser.parse_args()
    try:
        result = calculate_budget(
            args.destination,
            args.duration,
            args.travel_style,
            include_access_transport=not args.local_only,
            access_transport_npr=args.access_transport_npr,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Budget calculation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
