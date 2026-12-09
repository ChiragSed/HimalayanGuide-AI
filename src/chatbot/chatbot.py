"""Two Gemini calls around deterministic, existing ML destination ranking."""

from __future__ import annotations

from copy import deepcopy
from typing import Annotated, Any, Literal

from pydantic import Field

from src.chatbot.intent_parser import (
    StrictModel,
    TravelPreferences,
    extract_intent,
    merge_preferences,
)
from src.chatbot.gemini_client import (
    AssistantError,
    InvalidModelResponseError,
    GeminiClient,
)
from src.chatbot.prompts import RESPONSE_PROMPT

MAX_MESSAGE_CHARS = 4000
MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_CHARS = 24000


class Message(StrictModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationState(StrictModel):
    preferences: TravelPreferences = Field(default_factory=TravelPreferences)
    messages: list[Message] = Field(default_factory=list)
    recommendations: list[dict[str, Any]] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)


class DestinationExplanation(StrictModel):
    destination: Annotated[str, Field(min_length=1, max_length=150)]
    explanation: Annotated[str, Field(min_length=1, max_length=1200)]


class AssistantAnswer(StrictModel):
    intro: Annotated[str, Field(min_length=1, max_length=2400)]
    explanations: Annotated[list[DestinationExplanation], Field(max_length=3)]
    follow_up: Annotated[str, Field(min_length=1, max_length=600)] | None


class ChatResult(StrictModel):
    message: str
    state: ConversationState
    search_performed: bool
    missing_fields: list[str]


def bounded_history(messages: list[Message]) -> list[Message]:
    """Drop oldest complete turns; structured preferences survive this window."""
    retained = list(messages[-MAX_HISTORY_MESSAGES:])
    while retained and sum(len(item.content) for item in retained) > MAX_HISTORY_CHARS:
        retained = retained[2:]
    return retained


class TravelAssistant:
    def __init__(
        self, client: GeminiClient, *, recommendation_engine=None, engine_factory=None
    ):
        self.client = client
        self._engine = recommendation_engine
        self._engine_factory = engine_factory

    def _recommend(self, preferences: TravelPreferences) -> list[dict]:
        if self._engine is None:
            from src.recommendation.recommender import RecommendationEngine

            self._engine = (
                self._engine_factory()
                if self._engine_factory
                else RecommendationEngine()
            )
        results = self._engine.recommend(preferences.engine_input(), top_k=3)
        catalog = {row["name"]: row for row in self._engine.destinations}
        grounded = []
        for recommendation in results:
            destination = catalog[recommendation["destination"]]
            grounded.append(
                {
                    **deepcopy(recommendation),
                    "catalog": {
                        key: destination[key]
                        for key in (
                            "description",
                            "activities",
                            "difficulty",
                            "cost_level",
                            "best_season",
                            "recommended_days",
                        )
                    },
                }
            )
        return grounded

    def reply(
        self,
        message: str,
        state: ConversationState | None = None,
        *,
        travel_context: dict | None = None,
    ) -> ChatResult:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Write a message to start planning.")
        message = message.strip()
        if len(message) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"Keep your message under {MAX_MESSAGE_CHARS:,} characters."
            )
        # Transactional state: either both API calls succeed, or the caller keeps
        # the old conversation. Retrying never stores a half-completed turn.
        current = state or ConversationState()
        history = [item.model_dump() for item in bounded_history(current.messages)]
        intent = extract_intent(
            message,
            current.preferences,
            history,
            self.client,
            clarifications=current.clarifications,
        )
        preferences = merge_preferences(current.preferences, intent)
        missing = preferences.missing_fields()
        changed = preferences != current.preferences or intent.reset_preferences
        search = (
            not missing
            and not intent.clarifications
            and (intent.action == "recommend" or changed)
        )
        recommendations = (
            []
            if changed or missing or intent.clarifications
            else deepcopy(current.recommendations)
        )
        if search:
            try:
                recommendations = self._recommend(preferences)
            except (OSError, ValueError, KeyError, RuntimeError):
                raise AssistantError(
                    "The destination recommendations couldn't be loaded. Please try again later."
                ) from None
        display_recommendations = bool(search) or intent.action == "recommend"
        answer = self.client.structured_response(
            RESPONSE_PROMPT,
            {
                "latest_message": message,
                "recent_conversation": history,
                "preferences": preferences.model_dump(mode="json", exclude_none=True),
                "missing_fields": (
                    missing if intent.action == "recommend" or changed else []
                ),
                "clarifications": intent.clarifications,
                "search_performed": bool(search),
                "recommendations": recommendations,
                "display_recommendations": display_recommendations,
                "application_context": deepcopy(travel_context or {}),
            },
            AssistantAnswer,
            max_output_tokens=2200,
        )
        expected = (
            [item["destination"] for item in recommendations]
            if display_recommendations
            else []
        )
        if [item.destination for item in answer.explanations] != expected:
            raise InvalidModelResponseError(
                "The assistant's explanation didn't match your ranked destinations. Please try again."
            )
        # Only the engine's names, order, and scores enter the result headings.
        parts = [answer.intro]
        for recommendation, explanation in zip(recommendations, answer.explanations):
            parts.append(
                f"### {recommendation['destination']} · {recommendation['match_score']:.2f}% match\n\n{explanation.explanation}"
            )
        if answer.follow_up:
            parts.append(answer.follow_up)
        text = "\n\n".join(parts)
        updated = ConversationState(
            preferences=preferences,
            recommendations=recommendations,
            clarifications=intent.clarifications,
            messages=bounded_history(
                [
                    *current.messages,
                    Message(role="user", content=message),
                    Message(role="assistant", content=text),
                ]
            ),
        )
        return ChatResult(
            message=text,
            state=updated,
            search_performed=bool(search),
            missing_fields=missing,
        )


def main() -> int:
    """One live turn for verifying locally configured API credentials."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Ask the Gemini travel assistant (requires GEMINI_API_KEY)."
    )
    parser.add_argument(
        "--message", required=True, help="Travel question or preferences"
    )
    args = parser.parse_args()
    try:
        with GeminiClient() as client:
            print(TravelAssistant(client).reply(args.message).message)
    except (AssistantError, ValueError, OSError) as error:
        # Configuration errors and the adapter's errors are safe for terminal output.
        message = (
            str(error)
            if isinstance(error, (AssistantError, ValueError))
            else "Unable to read the local assistant configuration."
        )
        parser.exit(1, f"Travel assistant: {message}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
