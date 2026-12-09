"""Translate the guided planner's language into the existing travel contract."""

from __future__ import annotations

STYLE_OPTIONS = {
    "Adventure": ("adventure", "Adventure"),
    "Relaxation": ("relaxed", "Nature"),
    "Culture": ("balanced", "Culture"),
    "Wildlife": ("balanced", "Wildlife"),
    "Spiritual": ("relaxed", "Religious"),
    "Family": ("family", "Family"),
    "Photography": ("balanced", "photography"),
}
DURATION_OPTIONS = {
    "1–2 days": 2,
    "3–4 days": 4,
    "5–7 days": 5,
    "8–14 days": 10,
    "14+ days": 16,
}
BUDGET_OPTIONS = {
    "Below NPR 10,000": 8000,
    "NPR 10,000–20,000": 15000,
    "NPR 20,000–40,000": 30000,
    "NPR 40,000–60,000": 50000,
    "Above NPR 60,000": 80000,
}
ACTIVITY_OPTIONS = {
    "Relaxed": ("low", "easy"),
    "Easy": ("low", "easy"),
    "Moderate": ("moderate", "moderate"),
    "Active": ("high", "challenging"),
    "Challenging": ("high", "challenging"),
}
INTEREST_OPTIONS = [
    "Trekking",
    "Adventure",
    "Nature",
    "Culture",
    "Wildlife",
    "Photography",
    "Food",
    "Spirituality",
]
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTH_SEASONS = {
    month: (
        "winter"
        if i in (0, 1, 11)
        else "spring" if i < 5 else "summer" if i < 8 else "autumn"
    )
    for i, month in enumerate(MONTHS)
}
DEFAULT_DRAFT = {
    "style": "Adventure",
    "duration_band": "5–7 days",
    "duration": 5,
    "budget_band": "NPR 20,000–40,000",
    "budget": 30000,
    "companion": "Friends",
    "interests": ["Trekking", "Photography"],
    "activity": "Moderate",
    "season": "autumn",
    "timing": "Season",
    "month": "October",
    "include_access_transport": True,
    "prioritize_weather": False,
}


def planner_preferences(draft: dict) -> dict:
    """Keep themed interests while adapting unsupported labels to trained values."""
    if not draft.get("interests"):
        raise ValueError("Choose at least one interest to find your journey.")
    style, theme = STYLE_OPTIONS[draft["style"]]
    aliases = {
        "Food": "food tasting",
        "Spirituality": "Religious",
        "Photography": "photography",
    }
    interests = list(
        dict.fromkeys(
            [*(aliases.get(item, item) for item in draft["interests"]), theme]
        )
    )
    fitness, difficulty = ACTIVITY_OPTIONS[draft["activity"]]
    return {
        "budget": draft["budget"],
        "duration": draft["duration"],
        "travel_style": style,
        "interests": interests,
        "fitness_level": fitness,
        "max_difficulty": difficulty,
        # Group is a presentation option. The trained social-travel category is friends.
        "travel_companion": (
            "friends" if draft["companion"] == "Group" else draft["companion"].lower()
        ),
        "season": (
            MONTH_SEASONS[draft["month"]]
            if draft["timing"] == "Month"
            else draft["season"]
        ),
    }


def filter_destinations(
    catalog,
    *,
    category="All",
    region="All",
    budget="All",
    difficulty="All",
    season="All",
    duration=90,
    search="",
):
    """Browse catalog facts without generating personalized recommendation scores."""
    return [
        row
        for row in catalog
        if (category == "All" or row["category"] == category)
        and (region == "All" or row["region"] == region)
        and (budget == "All" or row["cost_level"] == budget)
        and (difficulty == "All" or row["difficulty"] == difficulty)
        and (season == "All" or season in row["best_season"].split(";"))
        and row["recommended_days"] <= duration
        and (
            not search
            or search.casefold() in f"{row['name']} {row['description']}".casefold()
        )
    ]
