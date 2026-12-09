"""Offline contracts: real SDK parsing with a mock HTTP transport, plus ML."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from google.genai import errors
from pydantic import BaseModel, ValidationError

from config.settings import DEFAULT_GEMINI_MODEL, GeminiSettings
from src.chatbot.chatbot import (
    AssistantAnswer,
    ConversationState,
    DestinationExplanation,
    Message,
    TravelAssistant,
)
from src.chatbot.intent_parser import TravelIntent, TravelPreferences
from src.chatbot.gemini_client import (
    AssistantError,
    GeminiClient,
    InvalidModelResponseError,
    MissingAPIKeyError,
    UNAVAILABLE_MESSAGE,
)
from src.chatbot.prompts import INTENT_PROMPT, RESPONSE_PROMPT
from src.recommendation.recommender import RecommendationEngine


def intent(**updates):
    return TravelIntent(
        action="recommend",
        preferences=TravelPreferences(**updates),
        reset_preferences=False,
        clear_fields=[],
        clarifications=[],
    )


def answer(
    recommendations=(), *, intro="Here are a few places for your trip.", follow_up=None
):
    return AssistantAnswer(
        intro=intro,
        explanations=[
            DestinationExplanation(
                destination=row["destination"],
                explanation="The listed activities suit your interests.",
            )
            for row in recommendations
        ],
        follow_up=follow_up,
    )


def scripted_client(*outputs):
    # Fixture responses replace only Gemini. They are never a runtime fallback.
    client = Mock(spec=GeminiClient)
    client.structured_response.side_effect = outputs
    return client


class SettingsTests(unittest.TestCase):
    def test_environment_overrides_dotenv_and_secret_is_not_in_repr(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            path.write_text(
                "GEMINI_API_KEY=file-test-credential\nGEMINI_MODEL=gemini-test-model\n",
                encoding="utf-8",
            )
            settings = GeminiSettings.load(
                path, environ={"GEMINI_API_KEY": "environment-test-credential"}
            )
            self.assertEqual(settings.api_key, "environment-test-credential")
            self.assertNotIn(settings.api_key, repr(settings))
            self.assertTrue(settings.configured)
            self.assertEqual(settings.model, "gemini-test-model")

    def test_default_and_environment_model_are_configurable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".env"
            default = GeminiSettings.load(path, environ={})
            self.assertEqual(default.model, DEFAULT_GEMINI_MODEL)
            custom = GeminiSettings.load(
                path,
                environ={
                    "GEMINI_MODEL": " gemini-custom-flash ",
                    "GEMINI_TIMEOUT_SECONDS": "17",
                },
            )
            self.assertEqual(custom.model, "gemini-custom-flash")
            self.assertEqual(custom.timeout_seconds, 17)

    def test_missing_key_fails_before_sdk_creation(self):
        with patch("src.chatbot.gemini_client.genai.Client") as sdk:
            for key in ("", " ", "your_gemini_api_key", "replace-me"):
                with self.subTest(key=key), self.assertRaises(MissingAPIKeyError) as error:
                    GeminiClient(GeminiSettings(api_key=key))
                self.assertEqual(
                    str(error.exception),
                    "AI Travel Assistant is not configured yet. "
                    "Add GEMINI_API_KEY to your .env file to enable the travel assistant.",
                )
            sdk.assert_not_called()

    def test_client_uses_official_endpoint_and_bounded_retries(self):
        with patch("src.chatbot.gemini_client.genai.Client") as sdk:
            with GeminiClient(GeminiSettings(api_key="test-only-credential")):
                pass
            self.assertEqual(sdk.call_args.kwargs["api_key"], "test-only-credential")
            options = sdk.call_args.kwargs["http_options"]
            self.assertEqual(options.timeout, 30000)
            self.assertEqual(options.retry_options.attempts, 2)
            self.assertEqual(
                options.retry_options.http_status_codes, [408, 429, 500, 502, 503, 504]
            )
            sdk.return_value.close.assert_called_once()

    def test_invalid_timeout_is_reported_without_echoing_value(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in ("nan", "inf", "0", "121", "SECRET-CANARY"):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "1 to 120") as error:
                    GeminiSettings.load(
                        Path(directory) / ".env", environ={"GEMINI_TIMEOUT_SECONDS": value}
                    )
                self.assertNotIn("SECRET-CANARY", str(error.exception))

    def test_invalid_model_is_reported_without_echoing_value(self):
        with tempfile.TemporaryDirectory() as directory:
            for model in ("", "SECRET-CANARY" * 20):
                with self.subTest(model=model), self.assertRaisesRegex(ValueError, "GEMINI_MODEL") as error:
                    GeminiSettings.load(
                        Path(directory) / ".env", environ={"GEMINI_MODEL": model}
                    )
                self.assertNotIn("SECRET-CANARY", str(error.exception))

    def test_sdk_initialization_error_has_a_safe_message(self):
        with patch("src.chatbot.gemini_client.genai.Client", side_effect=ValueError("SECRET-CANARY")):
            with self.assertRaises(AssistantError) as error:
                GeminiClient(GeminiSettings(api_key="test-only-credential"))
            self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)


class LegacyContractTests:
    def client(self, *, result=None, text=None, model=DEFAULT_GEMINI_MODEL, api_key=""):
        sdk = Mock()
        if isinstance(result, BaseModel):
            result = result.model_dump(mode="json")
        sdk.models.generate_content.return_value = SimpleNamespace(
            parsed=result,
            text=text if text is not None else (
                json.dumps(result) if result is not None else None
            ),
        )
        return GeminiClient(
            GeminiSettings(api_key=api_key, model=model), sdk_client=sdk
        ), sdk

    def test_legacy_contract_fixture(self):
        requests = []
        extracted = intent(
            budget=30000,
            duration=5,
            interests=["Adventure"],
            travel_companion="friends",
        )

        def handler(request):
            requests.append(json.loads(request.content))
            self.assertEqual(request.url.host, "generativelanguage.googleapis.com")
            self.assertEqual(request.headers["authorization"], "Bearer test-only-credential")
            return httpx.Response(
                200, json=api_response(extracted.model_dump(mode="json"))
            )

        result = self.client(handler).structured_response(
            INTENT_PROMPT,
            {
                "latest_message": "I have NPR 30000, 5 days and want adventure with friends."
            },
            TravelIntent,
        )
        self.assertEqual(result.preferences.budget, 30000)
        self.assertEqual(
            result.preferences.missing_fields(), ["fitness_level", "season"]
        )
        request = requests[0]
        self.assertEqual(request["model"], DEFAULT_GEMINI_MODEL)
        self.assertTrue(request["response_format"]["json_schema"]["strict"])
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertEqual(request["max_tokens"], 1600)
        self.assertNotIn("reasoning_effort", request)
        self.assertNotIn("store", request)
        self.assertNotIn("max_output_tokens", request)
        self.assertEqual(request["messages"][0], {"role": "system", "content": INTENT_PROMPT})
        self.assertEqual(request["messages"][1]["role"], "user")
        self.assertEqual(
            json.loads(request["messages"][1]["content"])["latest_message"],
            "I have NPR 30000, 5 days and want adventure with friends.",
        )
        transmitted = request["response_format"]["json_schema"]["schema"]
        self.assertNotIn('"default":', json.dumps(transmitted))
        self.assertNotIn('"minLength":', json.dumps(transmitted))
        self.assertNotIn('"maxLength":', json.dumps(transmitted))
        preferences_schema = transmitted["$defs"]["TravelPreferences"]
        self.assertEqual(set(preferences_schema["required"]), set(TravelPreferences.model_fields))
        self.assertFalse(preferences_schema["additionalProperties"])
        self.assertIn('"maximum": 1000000000', json.dumps(transmitted))
        self.assertIn('"maxItems": 20', json.dumps(transmitted))
        self.assertNotIn("test-only-credential", json.dumps(requests[0]))

    def test_real_sdk_parses_second_call_response_schema(self):
        value = answer(
            intro="Which season and fitness level should I plan for?",
            follow_up="What feels right for you?",
        )
        client = self.client(
            lambda _: httpx.Response(
                200, json=api_response(value.model_dump(mode="json"))
            )
        )
        self.assertEqual(
            client.structured_response(RESPONSE_PROMPT, {}, AssistantAnswer), value
        )

    def test_real_sdk_sends_custom_model_and_requested_token_limit(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=api_response(intent().model_dump(mode="json")))

        result = self.client(handler, model="gemini-custom-flash").structured_response(
            INTENT_PROMPT, {}, TravelIntent, max_output_tokens=1400
        )
        self.assertEqual(result, intent())
        self.assertEqual(requests[0]["model"], "gemini-custom-flash")
        self.assertEqual(requests[0]["max_tokens"], 1400)
        # Thinking can be disabled only on compatible 2.5 Flash models.
        self.assertNotIn("reasoning_effort", requests[0])

    def test_refusal_and_incomplete_output_are_not_presented_as_recommendations(self):
        for response in (
            api_response(refusal=True),
            api_response(intent().model_dump(mode="json"), finish_reason="length"),
            api_response(intent().model_dump(mode="json"), finish_reason="content_filter"),
        ):
            with self.subTest(response=response["choices"][0]["finish_reason"]):
                client = self.client(
                    lambda _, value=response: httpx.Response(200, json=value)
                )
                with self.assertRaises(InvalidModelResponseError):
                    client.structured_response(INTENT_PROMPT, {}, TravelIntent)

    def test_invalid_schema_is_rejected(self):
        client = self.client(
            lambda _: httpx.Response(
                200, json=api_response({"action": "invent_destinations"})
            )
        )
        with self.assertRaises(InvalidModelResponseError):
            client.structured_response(INTENT_PROMPT, {}, TravelIntent)

    def test_malformed_or_empty_completion_never_reaches_application_state(self):
        valid = api_response(intent().model_dump(mode="json"))
        responses = [{}, {**valid, "choices": []}, {**valid, "choices": None}]
        for content in (None, "", " ", "{", "SECRET-CANARY", '"plain text"'):
            response = deepcopy(valid)
            response["choices"][0]["message"]["content"] = content
            responses.append(response)
        response = deepcopy(valid)
        response["choices"][0]["message"] = None
        responses.append(response)
        response = deepcopy(valid)
        response["choices"][0]["message"]["role"] = "user"
        responses.append(response)
        for response in responses:
            with self.subTest(response=response):
                client = self.client(lambda _, value=response: httpx.Response(200, json=value))
                with self.assertRaises(AssistantError) as error:
                    client.structured_response(INTENT_PROMPT, {}, TravelIntent)
                self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)

    def test_unrequested_tool_call_or_multiple_choices_are_rejected(self):
        valid = api_response(intent().model_dump(mode="json"))
        tool_call = deepcopy(valid)
        tool_call["choices"][0]["message"]["tool_calls"] = [{
            "id": "call_test", "type": "function",
            "function": {"name": "invent_destination", "arguments": "{}"},
        }]
        multiple = deepcopy(valid)
        multiple["choices"].append(deepcopy(multiple["choices"][0]))
        for response in (tool_call, multiple):
            with self.subTest(response=response):
                client = self.client(lambda _, value=response: httpx.Response(200, json=value))
                with self.assertRaises(InvalidModelResponseError) as error:
                    client.structured_response(INTENT_PROMPT, {}, TravelIntent)
                self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)

    def test_original_string_length_validation_remains_in_force_locally(self):
        too_long = answer().model_dump(mode="json")
        too_long["intro"] = "x" * 2401
        client = self.client(lambda _: httpx.Response(200, json=api_response(too_long)))
        with self.assertRaises(InvalidModelResponseError) as error:
            client.structured_response(RESPONSE_PROMPT, {}, AssistantAnswer)
        self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)

    def test_schema_and_payload_errors_are_safe_without_a_network_request(self):
        handler = Mock()
        client = self.client(handler)
        with patch.object(TravelIntent, "model_json_schema", side_effect=ValueError("SECRET-CANARY")):
            with self.assertRaises(InvalidModelResponseError) as error:
                client.structured_response(INTENT_PROMPT, {}, TravelIntent)
            self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)
        for payload in ({"amount": float("nan")}, {"secret": object()}):
            with self.subTest(payload=payload), self.assertRaises(InvalidModelResponseError) as error:
                client.structured_response(INTENT_PROMPT, payload, TravelIntent)
            self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)
        handler.assert_not_called()

    def test_malformed_http_json_has_a_safe_message(self):
        client = self.client(lambda _: httpx.Response(200, content=b"SECRET-CANARY", headers={"content-type": "application/json"}))
        with self.assertRaises(AssistantError) as error:
            client.structured_response(INTENT_PROMPT, {}, TravelIntent)
        self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)

    def test_api_failures_never_echo_error_bodies(self):
        categories = {
            400: "invalid_request",
            401: "authentication",
            403: "permission/API access",
            404: "model_not_found",
            429: "quota/rate limit",
            500: "server/transient",
            503: "server/transient",
        }
        for status in (400, 401, 403, 404, 429, 500, 503):
            with self.subTest(status=status):
                client = self.client(
                    lambda _, code=status: httpx.Response(
                        code,
                        json={
                            "error": {
                                "message": "SECRET-CANARY test-only-credential",
                                "type": "test_error",
                            }
                        },
                    )
                )
                client.settings = GeminiSettings(
                    api_key="test-only-credential", model=DEFAULT_GEMINI_MODEL
                )
                with self.assertLogs("src.chatbot.gemini_client", level="ERROR") as logs:
                    with self.assertRaises(AssistantError) as error:
                        client.structured_response(INTENT_PROMPT, {}, TravelIntent)
                self.assertNotIn("SECRET-CANARY", str(error.exception))
                self.assertEqual(str(error.exception), UNAVAILABLE_MESSAGE)
                self.assertIn(f"HTTP status: {status}", logs.output[0])
                self.assertIn(f"Error type: {categories[status]}", logs.output[0])
                self.assertIn("Message: SECRET-CANARY [REDACTED]", logs.output[0])
                self.assertNotIn("test-only-credential", logs.output[0])

    def test_network_timeout_has_a_safe_message(self):
        def timeout(request):
            raise httpx.ReadTimeout("SECRET-CANARY", request=request)

        with self.assertRaisesRegex(AssistantError, "temporarily unavailable"):
            self.client(timeout).structured_response(INTENT_PROMPT, {}, TravelIntent)


class SDKContractTests(unittest.TestCase):
    def client(self, *, result=None, text=None, model=DEFAULT_GEMINI_MODEL, api_key=""):
        sdk = Mock()
        if isinstance(result, BaseModel):
            result = result.model_dump(mode="json")
        sdk.models.generate_content.return_value = SimpleNamespace(
            parsed=result,
            text=text if text is not None else (
                json.dumps(result) if result is not None else None
            ),
        )
        return GeminiClient(
            GeminiSettings(api_key=api_key, model=model), sdk_client=sdk
        ), sdk

    def test_official_sdk_gets_typed_json_request_and_parses_intent(self):
        extracted = intent(
            budget=30000, duration=5, interests=["Adventure"], travel_companion="friends"
        )
        client, sdk = self.client(result=extracted)
        result = client.structured_response(
            INTENT_PROMPT,
            {"latest_message": "I have NPR 30000, 5 days and want adventure with friends."},
            TravelIntent,
        )
        self.assertEqual(result.preferences.budget, 30000)
        self.assertEqual(result.preferences.missing_fields(), ["fitness_level", "season"])
        request = sdk.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], DEFAULT_GEMINI_MODEL)
        self.assertEqual(
            json.loads(request["contents"])["latest_message"],
            "I have NPR 30000, 5 days and want adventure with friends.",
        )
        config = request["config"]
        self.assertIsNone(config.response_schema)
        self.assertEqual(config.response_json_schema["type"], "object")
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertEqual(config.max_output_tokens, 1600)
        self.assertIn(INTENT_PROMPT, config.system_instruction)
        self.assertIn("HimalayanGuide AI Travel Assistant", config.system_instruction)

    def test_official_sdk_parses_response_model(self):
        value = answer(
            intro="Which season and fitness level should I plan for?",
            follow_up="What feels right for you?",
        )
        client, _ = self.client(result=value)
        self.assertEqual(
            client.structured_response(RESPONSE_PROMPT, {}, AssistantAnswer), value
        )

    def test_custom_model_and_token_limit_are_forwarded(self):
        client, sdk = self.client(result=intent(), model="gemini-custom-flash")
        client.structured_response(INTENT_PROMPT, {}, TravelIntent, max_output_tokens=900)
        request = sdk.models.generate_content.call_args.kwargs
        self.assertEqual(request["model"], "gemini-custom-flash")
        self.assertEqual(request["config"].max_output_tokens, 900)

    def test_text_response_fallback_is_schema_validated(self):
        value = intent()
        client, _ = self.client(text=value.model_dump_json())
        self.assertEqual(
            client.structured_response(INTENT_PROMPT, {}, TravelIntent), value
        )

    def test_invalid_and_empty_outputs_are_rejected(self):
        for text in ("", "not-json", '{"action":"not-supported"}'):
            with self.subTest(text=text):
                client, _ = self.client(text=text)
                with self.assertRaises(InvalidModelResponseError):
                    client.structured_response(INTENT_PROMPT, {}, TravelIntent)

    def test_google_api_errors_are_logged_without_leaking_secrets(self):
        statuses = {
            400: "invalid_request",
            401: "authentication",
            403: "permission/API access",
            404: "model_not_found",
            429: "quota/rate limit",
            503: "temporary_service_unavailable",
        }
        for status, category in statuses.items():
            with self.subTest(status=status):
                client, sdk = self.client(api_key="test-only-credential")
                sdk.models.generate_content.side_effect = errors.APIError(
                    status,
                    {"error": {"message": "SECRET-CANARY test-only-credential"}},
                )
                with self.assertLogs(
                    "src.chatbot.gemini_client", level="ERROR"
                ) as logs:
                    with self.assertRaises(AssistantError) as raised:
                        client.structured_response(INTENT_PROMPT, {}, TravelIntent)
                self.assertEqual(str(raised.exception), UNAVAILABLE_MESSAGE)
                self.assertIn(f"Status: {status}", logs.output[0])
                self.assertIn(f"Type: {category}", logs.output[0])
                self.assertIn("SECRET-CANARY [REDACTED]", logs.output[0])
                self.assertNotIn("test-only-credential", logs.output[0])

    def test_network_timeout_is_sanitized(self):
        client, sdk = self.client(api_key="test-only-credential")
        sdk.models.generate_content.side_effect = httpx.ReadTimeout(
            "test-only-credential"
        )
        with self.assertLogs(
            "src.chatbot.gemini_client", level="ERROR"
        ) as logs:
            with self.assertRaises(AssistantError):
                client.structured_response(INTENT_PROMPT, {}, TravelIntent)
        self.assertNotIn("test-only-credential", logs.output[0])


class ConversationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = RecommendationEngine()
        cls.complete = TravelPreferences(
            budget=30000,
            duration=5,
            travel_style="adventure",
            interests=["Adventure"],
            fitness_level="moderate",
            travel_companion="friends",
            season="autumn",
        )

    def test_two_llm_calls_wrap_real_ml_results_without_changing_scores(self):
        expected = self.engine.recommend(self.complete.engine_input(), top_k=3)
        client = scripted_client(
            intent(**self.complete.model_dump(mode="json", exclude_none=True)),
            answer(expected),
        )
        result = TravelAssistant(client, recommendation_engine=self.engine).reply(
            "My travel preferences are in this message."
        )
        self.assertEqual(client.structured_response.call_count, 2)
        self.assertEqual(
            client.structured_response.call_args_list[0].args[0], INTENT_PROMPT
        )
        self.assertEqual(
            client.structured_response.call_args_list[1].args[0], RESPONSE_PROMPT
        )
        self.assertTrue(result.search_performed)
        self.assertEqual(result.state.preferences.budget, 30000)
        self.assertEqual(
            [row["destination"] for row in result.state.recommendations],
            [row["destination"] for row in expected],
        )
        for actual, original in zip(result.state.recommendations, expected):
            self.assertEqual(actual["match_score"], original["match_score"])
            self.assertIn(f"{original['match_score']:.2f}% match", result.message)

    def test_partial_request_then_follow_up_retains_exact_amount(self):
        expected = self.engine.recommend(self.complete.engine_input(), top_k=3)
        client = scripted_client(
            intent(
                budget=30000,
                duration=5,
                travel_style="adventure",
                interests=["Adventure"],
                travel_companion="friends",
            ),
            answer(
                intro="That gives us a good starting point.",
                follow_up="What season are you traveling in, and how active would you like to be?",
            ),
            intent(fitness_level="moderate", season="autumn"),
            answer(expected),
        )
        factory = Mock(return_value=self.engine)
        assistant = TravelAssistant(client, engine_factory=factory)
        initial = assistant.reply(
            "I have NPR 30000, 5 days and want adventure with friends."
        )
        self.assertFalse(initial.search_performed)
        factory.assert_not_called()
        final = assistant.reply("Autumn, and moderate fitness.", initial.state)
        factory.assert_called_once()
        self.assertEqual(final.state.preferences.budget, 30000)
        self.assertEqual(final.state.preferences.travel_companion, "friends")
        self.assertEqual(len(final.state.messages), 4)

    def test_general_conversation_is_llm_generated_without_loading_models(self):
        extracted = intent()
        extracted.action = "chat"
        factory = Mock()
        client = scripted_client(
            extracted, answer(intro="Hello! What would you enjoy discovering in Nepal?")
        )
        result = TravelAssistant(client, engine_factory=factory).reply("Hello")
        factory.assert_not_called()
        self.assertEqual(
            result.message, "Hello! What would you enjoy discovering in Nepal?"
        )
        self.assertEqual(
            client.structured_response.call_args.args[1]["missing_fields"], []
        )

    def test_app_context_only_enters_conversation_call_and_keeps_ml_ranking(self):
        recommendations = self.engine.recommend(self.complete.engine_input(), top_k=3)
        context = {
            "selected_destination": {"name": recommendations[0]["destination"]},
            "itinerary": [{"day": 1, "activity": "Arrive and explore"}],
            "weather": {"temperature": 22, "provider": "Open-Meteo"},
        }
        original = deepcopy(context)
        extracted = intent()
        extracted.action = "chat"
        client = scripted_client(
            extracted,
            answer(intro="The application's supplied itinerary starts with arrival."),
        )
        engine = Mock()
        state = ConversationState(preferences=self.complete, recommendations=recommendations)
        result = TravelAssistant(client, recommendation_engine=engine).reply(
            "Explain my itinerary and today's weather.", state, travel_context=context
        )
        engine.recommend.assert_not_called()
        self.assertFalse(result.search_performed)
        self.assertEqual(result.state.recommendations, recommendations)
        self.assertEqual(state.recommendations, recommendations)
        self.assertNotIn("application_context", client.structured_response.call_args_list[0].args[1])
        supplied = client.structured_response.call_args_list[1].args[1]["application_context"]
        self.assertEqual(supplied, context)
        self.assertIsNot(supplied, context)
        supplied["selected_destination"]["name"] = "Changed by a test"
        self.assertEqual(context, original)

    def test_corrections_rerank_and_explicit_clear_does_not_keep_stale_results(self):
        state = ConversationState(preferences=self.complete)
        cleared = intent()
        cleared.clear_fields = ["season"]
        client = scripted_client(
            cleared, answer(follow_up="Which season would you prefer?")
        )
        result = TravelAssistant(client).reply(
            "I haven't decided the season after all.", state
        )
        self.assertIsNone(result.state.preferences.season)
        self.assertEqual(result.state.recommendations, [])
        self.assertEqual(state.preferences.season, "autumn")

    def test_follow_up_uses_existing_results_without_repeating_or_reranking(self):
        recommendations = self.engine.recommend(self.complete.engine_input(), top_k=3)
        state = ConversationState(
            preferences=self.complete, recommendations=recommendations
        )
        update = intent()
        update.action = "chat"
        client = scripted_client(
            update,
            answer(
                intro="You're welcome. We can refine the plan whenever you're ready."
            ),
        )
        engine = Mock()
        result = TravelAssistant(client, recommendation_engine=engine).reply(
            "Thanks!", state
        )
        engine.recommend.assert_not_called()
        self.assertFalse(result.search_performed)
        self.assertNotIn("% match", result.message)
        self.assertEqual(result.state.recommendations, recommendations)
        self.assertFalse(
            client.structured_response.call_args.args[1]["display_recommendations"]
        )

    def test_new_trip_resets_old_preferences(self):
        update = intent(duration=2)
        update.reset_preferences = True
        client = scripted_client(
            update, answer(follow_up="What budget and interests do you have in mind?")
        )
        result = TravelAssistant(client).reply(
            "New trip, just two days.", ConversationState(preferences=self.complete)
        )
        self.assertIsNone(result.state.preferences.budget)
        self.assertIsNone(result.state.preferences.fitness_level)
        self.assertEqual(result.state.preferences.duration, 2)

    def test_ambiguities_stay_in_context_until_resolved(self):
        state = ConversationState(
            preferences=self.complete,
            clarifications=["Confirm whether this is a group budget."],
        )
        update = intent()
        update.clarifications = state.clarifications
        client = scripted_client(update, answer(follow_up="Is that amount per person?"))
        result = TravelAssistant(client).reply("We are friends.", state)
        self.assertFalse(result.search_performed)
        self.assertEqual(result.state.clarifications, state.clarifications)
        self.assertEqual(
            client.structured_response.call_args_list[0].args[1][
                "unresolved_clarifications"
            ],
            state.clarifications,
        )

    def test_no_matches_does_not_fabricate_alternatives(self):
        client = scripted_client(
            intent(
                budget=1000,
                duration=1,
                interests=["Trekking"],
                fitness_level="low",
                season="summer",
            ),
            answer(
                intro="No destinations meet all those preferences.",
                follow_up="Could your season or budget change?",
            ),
        )
        result = TravelAssistant(client, recommendation_engine=self.engine).reply(
            "A very small summer trip."
        )
        self.assertTrue(result.search_performed)
        self.assertEqual(result.state.recommendations, [])
        self.assertNotIn("% match", result.message)

    def test_invented_destinations_or_reordering_are_rejected(self):
        expected = self.engine.recommend(self.complete.engine_input(), top_k=3)
        for bad in ([{"destination": "Invented Resort"}], list(reversed(expected))):
            client = scripted_client(
                intent(**self.complete.model_dump(mode="json", exclude_none=True)),
                answer(bad),
            )
            with self.assertRaises(InvalidModelResponseError):
                TravelAssistant(client, recommendation_engine=self.engine).reply(
                    "Plan my trip."
                )

    def test_response_failure_leaves_existing_state_unchanged(self):
        current = ConversationState(preferences=self.complete)
        before = deepcopy(current.model_dump(mode="json"))
        client = scripted_client(
            intent(budget=50000), AssistantError("Temporary outage")
        )
        with self.assertRaises(AssistantError):
            TravelAssistant(client, recommendation_engine=self.engine).reply(
                "Make the budget fifty thousand.", current
            )
        self.assertEqual(current.model_dump(mode="json"), before)

    def test_history_is_bounded_but_structured_preferences_survive(self):
        messages = [
            Message(role=role, content="Previous conversation.")
            for _ in range(10)
            for role in ("user", "assistant")
        ]
        update = intent()
        update.action = "chat"
        client = scripted_client(
            update, answer(intro="You can continue planning this trip.")
        )
        result = TravelAssistant(client).reply(
            "Thanks", ConversationState(preferences=self.complete, messages=messages)
        )
        self.assertLessEqual(len(result.state.messages), 12)
        self.assertEqual(result.state.preferences, self.complete)
        self.assertLessEqual(
            len(
                client.structured_response.call_args_list[0].args[1][
                    "recent_conversation"
                ]
            ),
            12,
        )

    def test_invalid_user_inputs_and_extracted_values_are_rejected(self):
        client = scripted_client()
        for message in ("", " " * 5, "x" * 4001):
            with self.assertRaises(ValueError):
                TravelAssistant(client).reply(message)
        client.structured_response.assert_not_called()
        for fields in (
            {"budget": True},
            {"budget": -1},
            {"duration": 2.5},
            {"duration": 91},
            {"interests": ["unknown"]},
            {"fitness_level": "superhuman"},
            {"season": "whenever"},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                TravelPreferences(**fields)

    def test_model_cannot_add_score_fields_to_explanation_schema(self):
        with self.assertRaises(ValidationError):
            DestinationExplanation(
                destination="Pokhara", explanation="An explanation", match_score=100
            )


if __name__ == "__main__":
    unittest.main()
