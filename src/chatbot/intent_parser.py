"""LLM extraction with typed validation and explicit preference updates."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.preprocessing.features import INTEREST_ACTIVITIES
from src.recommendation.ranking import ACTIVITY_CATEGORIES
from src.chatbot.gemini_client import GeminiClient
from src.chatbot.prompts import INTENT_PROMPT

# Use the same supported interest vocabulary as the recommendation engine.
Interest = Enum(
    "Interest",
    {
        f"interest_{index}": name
        for index, name in enumerate(
            dict.fromkeys((*INTEREST_ACTIVITIES, *ACTIVITY_CATEGORIES))
        )
    },
    type=str,
)
PreferenceName = Literal[
    "budget",
    "duration",
    "travel_style",
    "interests",
    "fitness_level",
    "travel_companion",
    "season",
    "max_difficulty",
]
NPRAmount = Annotated[
    float, Field(strict=True, ge=0, le=1_000_000_000, allow_inf_nan=False)
]


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", use_enum_values=True, validate_assignment=True
    )


class TravelPreferences(StrictModel):
    budget: NPRAmount | Literal["low", "medium", "high"] | None = None
    duration: Annotated[int, Field(strict=True, ge=1, le=90)] | None = None
    travel_style: (
        Literal["balanced", "relaxed", "active", "adventure", "trekking", "family"]
        | None
    ) = None
    interests: Annotated[list[Interest], Field(min_length=1, max_length=20)] | None = (
        None
    )
    fitness_level: Literal["low", "moderate", "high"] | None = None
    travel_companion: Literal["solo", "couple", "friends", "family"] | None = None
    season: Literal["spring", "summer", "autumn", "winter"] | None = None
    max_difficulty: Literal["easy", "moderate", "challenging"] | None = None

    def missing_fields(self) -> list[str]:
        return [
            field
            for field in ("budget", "duration", "interests", "fitness_level", "season")
            if getattr(self, field) is None
        ]

    def engine_input(self) -> dict:
        if self.missing_fields():
            raise ValueError("Required preferences must be provided before ranking.")
        data = self.model_dump(mode="json", exclude_none=True)
        data.setdefault("travel_style", "balanced")
        data.setdefault("travel_companion", "solo")
        return data


class TravelIntent(StrictModel):
    action: Literal["recommend", "chat"]
    preferences: TravelPreferences
    reset_preferences: bool
    clear_fields: list[PreferenceName]
    clarifications: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=300)]], Field(max_length=8)
    ]

    @model_validator(mode="after")
    def no_conflicting_updates(self):
        if any(
            getattr(self.preferences, field) is not None for field in self.clear_fields
        ):
            raise ValueError(
                "A preference cannot be cleared and set in the same update."
            )
        return self


def extract_intent(
    message: str,
    preferences: TravelPreferences,
    history: list[dict],
    client: GeminiClient,
    *,
    clarifications: list[str] | None = None,
) -> TravelIntent:
    return client.structured_response(
        INTENT_PROMPT,
        {
            "latest_message": message,
            "known_preferences": preferences.model_dump(mode="json"),
            "recent_conversation": history,
            "unresolved_clarifications": clarifications or [],
        },
        TravelIntent,
        max_output_tokens=1400,
    )


def merge_preferences(
    current: TravelPreferences, intent: TravelIntent
) -> TravelPreferences:
    """Apply only model-extracted updates; no natural-language parsing here."""
    values = {} if intent.reset_preferences else current.model_dump(mode="json")
    values.update({field: None for field in intent.clear_fields})
    values.update(intent.preferences.model_dump(mode="json", exclude_none=True))
    return TravelPreferences.model_validate(values)
