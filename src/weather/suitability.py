"""Transparent weather heuristics for general sightseeing, on a 0–100 scale.

This score is independent of the destination preference model. It is neither a
trail safety assessment nor a forecast for the whole trip.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

# Open-Meteo WMO interpretation codes: https://open-meteo.com/en/docs
CLEAR = {0, 1, 2, 3}
REDUCED_VISIBILITY = {45}
SEVERE = {65, 82, 95, 96, 97, 99}
RAIN = {51, 53, 55, 61, 63, 80, 81}
FROZEN = {48, 56, 57, 66, 67, 71, 73, 75, 77, 85, 86}
KNOWN_CONDITIONS = CLEAR | REDUCED_VISIBILITY | SEVERE | RAIN | FROZEN


def bounded_number(value: Any, minimum: float, maximum: float) -> float | None:
    """Accept provider numeric strings while rejecting booleans and NaN."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if math.isfinite(result) and minimum <= result <= maximum else None


def unknown_suitability(
    reason: str = "Complete, fresh weather is needed to assess travel conditions.",
) -> dict:
    return {"score": None, "label": "Unknown", "reasons": [reason]}


def travel_suitability_score(weather: Mapping[str, Any]) -> dict:
    """Rate current conditions and today's forecast; missing data stays unknown.

    Excellent >=85, Good >=70, Fair >=50, Poor <50. Unknown conditions cannot
    improve the score. Call weather_for_display() when using a stored reading.
    """
    temperature = bounded_number(weather.get("temperature"), -90, 65)
    humidity = bounded_number(weather.get("humidity"), 0, 100)
    rain = bounded_number(weather.get("rain_probability"), 0, 100)
    wind = bounded_number(weather.get("wind_kph"), 0, 500)
    forecast_wind = bounded_number(weather.get("forecast_maxwind_kph"), 0, 500)
    codes = (weather.get("condition_code"), weather.get("forecast_condition_code"))
    if (
        weather.get("status", "ok") != "ok"
        or any(
            value is None
            for value in (temperature, humidity, rain, wind, forecast_wind)
        )
        or any(
            not isinstance(code, int)
            or isinstance(code, bool)
            or code not in KNOWN_CONDITIONS
            for code in codes
        )
    ):
        return unknown_suitability()

    score, cap, reasons = 100.0, 100, []
    if 10 <= temperature <= 28:
        reasons.append("Comfortable temperature for sightseeing")
    elif 5 <= temperature < 10 or 28 < temperature <= 33:
        score -= 15
        reasons.append("Allow for cool or warm conditions outdoors")
    elif 0 <= temperature < 5 or 33 < temperature <= 38:
        score -= 35
        reasons.append("Cold or hot conditions may limit outdoor activities")
    else:
        score -= 60
        reasons.append("Temperature is demanding for outdoor travel")
    score -= 0.45 * rain
    if rain >= 80:
        cap = min(cap, 45)
    elif rain >= 50:
        cap = min(cap, 65)
    reasons.append(f"{rain:g}% chance of rain today")
    conditions = set(codes)
    if conditions & SEVERE:
        cap = min(cap, 25)
        reasons.append(
            "Storms, heavy precipitation, or severe visibility conditions limit outdoor plans"
        )
    if conditions & FROZEN:
        cap = min(cap, 35)
        reasons.append("Snow or freezing conditions may affect travel")
    if conditions & REDUCED_VISIBILITY:
        cap = min(cap, 60)
        reasons.append("Reduced visibility may affect views and travel")
    if conditions & RAIN:
        score -= 10
    strongest_wind = max(wind, forecast_wind)
    if strongest_wind >= 60:
        cap = min(cap, 25)
        reasons.append("Strong winds may disrupt outdoor activities")
    elif strongest_wind >= 40:
        score -= 25
        reasons.append("Windy conditions call for sheltered activities")
    elif strongest_wind >= 25:
        score -= 10
        reasons.append("Expect breezy conditions")
    if humidity >= 85 and temperature >= 28:
        score -= 10
        reasons.append("High humidity may make the heat feel less comfortable")
    result = round(max(0, min(score, cap)))
    label = (
        "Excellent"
        if result >= 85
        else "Good" if result >= 70 else "Fair" if result >= 50 else "Poor"
    )
    return {"score": result, "label": label, "reasons": reasons}
