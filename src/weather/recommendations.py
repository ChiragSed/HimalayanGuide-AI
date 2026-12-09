"""Add current weather after the model's destination constraints and ranking."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from src.weather.weather_api import WeatherClient, get_weather, weather_is_fresh


def enrich_recommendations(
    recommendations: list[dict],
    *,
    prioritize_weather: bool = False,
    refresh: bool = False,
    client: WeatherClient | None = None,
) -> list[dict]:
    """Annotate model results; optionally sort today's trips by 80% match + 20% weather.

    Match scores and destination eligibility remain the model's responsibility.
    All candidates must have fresh suitability scores before weather can reorder
    them, so an API outage never rewards or penalizes an unknown location.
    """
    results = deepcopy(recommendations)
    if not results:
        return results

    def check(item):
        item["weather"] = get_weather(item, refresh=refresh, client=client)
        item["weather_adjusted_score"] = None
        item["weather_order_applied"] = False
        return item

    with ThreadPoolExecutor(max_workers=min(3, len(results))) as executor:
        results = list(executor.map(check, results))
    complete = all(
        weather_is_fresh(item["weather"])
        and item["weather"]["suitability"]["score"] is not None
        for item in results
    )
    if prioritize_weather and complete:
        for item in results:
            item["weather_adjusted_score"] = round(
                0.8 * item["match_score"]
                + 0.2 * item["weather"]["suitability"]["score"],
                2,
            )
            item["weather_order_applied"] = True
        results.sort(key=lambda item: item["weather_adjusted_score"], reverse=True)
    return results
