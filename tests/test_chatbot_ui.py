"""Streamlit session flow with explicit API-boundary fixtures, no live billing."""

from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from streamlit.runtime.pages_manager import PagesManager

from config.settings import GeminiSettings
from src.chatbot.chatbot import ChatResult, ConversationState, Message
from src.chatbot.gemini_client import AssistantError, UNAVAILABLE_MESSAGE
from app.services import assistant_travel_context, catalog_journey, destination_catalog
from tests.test_weather import fixture_client

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"


def chatbot():
    return (
        AppTest.from_file(str(APP), default_timeout=45)
        .run()
        .switch_page("pages/assistant.py")
        .run()
    )


class ChatbotUITests(unittest.TestCase):
    def test_cold_direct_link_renders_the_shared_application_frame(self):
        # Reproduce Streamlit's initial pages/ discovery before st.navigation
        # has run, as happens when a server's first request is /chatbot.
        with (
            patch.object(PagesManager, "uses_pages_directory", True),
            patch("config.settings.GeminiSettings.load", return_value=GeminiSettings()),
        ):
            app = (
                AppTest.from_file(str(APP), default_timeout=45)
                .switch_page("pages/assistant.py")
                .run()
            )
            self.assertFalse(app.exception)
            self.assertEqual(
                [link.proto.label for link in app.get("page_link")],
                [
                    "Home",
                    "Discover",
                    "Plan My Journey",
                    "Assistant",
                    "Weather",
                    "My Journey",
                ],
            )
            self.assertTrue(app.chat_input[0].disabled)

    def test_no_key_shows_setup_state_and_disables_submissions(self):
        with (
            patch("config.settings.GeminiSettings.load", return_value=GeminiSettings()),
            patch("app.services.respond_to_chat") as api,
        ):
            app = chatbot()
            self.assertFalse(app.exception)
            self.assertTrue(app.chat_input[0].disabled)
            self.assertTrue(any("AI Travel Assistant is not configured yet." in item.value for item in app.info))
            self.assertTrue(any("GEMINI_API_KEY" in item.value for item in app.info))
            api.assert_not_called()
            app.switch_page("pages/discover.py").run()
            self.assertFalse(app.exception)
            self.assertTrue(app.selectbox)

    def test_messages_survive_reruns_and_reset_clears_conversation(self):
        state = ConversationState(
            messages=[
                Message(role="user", content="Hello"),
                Message(role="assistant", content="What would you enjoy discovering?"),
            ]
        )
        result = ChatResult(
            message=state.messages[-1].content,
            state=state,
            search_performed=False,
            missing_fields=[],
        )
        with (
            patch(
                "config.settings.GeminiSettings.load",
                return_value=GeminiSettings(api_key="test-only"),
            ),
            patch("app.services.respond_to_chat", return_value=result) as api,
        ):
            app = chatbot()
            app.chat_input[0].set_value("Hello").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_message), 2)
            self.assertEqual(api.call_count, 1)
            self.assertFalse(any("test-only" in item.value for item in app.markdown))
            self.assertFalse(any("test-only" in item.value for item in app.caption))
            self.assertNotIn("api_key", app.session_state["assistant_state"])
            app.run()
            self.assertEqual(api.call_count, 1)
            app.button(key="reset_assistant").click().run()
            self.assertFalse(app.exception)
            self.assertNotIn("assistant_state", app.session_state.filtered_state)
            self.assertEqual(len(app.chat_message), 0)

    def test_failed_request_waits_for_explicit_retry(self):
        state = ConversationState(
            messages=[
                Message(role="user", content="Hello"),
                Message(
                    role="assistant", content="Hello, how can I help you explore Nepal?"
                ),
            ]
        )
        result = ChatResult(
            message=state.messages[-1].content,
            state=state,
            search_performed=False,
            missing_fields=[],
        )
        with (
            patch(
                "config.settings.GeminiSettings.load",
                return_value=GeminiSettings(api_key="test-only"),
            ),
            patch(
                "app.services.respond_to_chat",
                side_effect=[AssistantError(UNAVAILABLE_MESSAGE), result],
            ) as api,
        ):
            app = chatbot()
            app.chat_input[0].set_value("Hello").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.error[0].value, UNAVAILABLE_MESSAGE)
            self.assertNotIn("assistant_state", app.session_state.filtered_state)
            app.run()
            self.assertEqual(api.call_count, 1)
            app.button(key="retry_assistant").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(api.call_count, 2)
            self.assertEqual(len(app.session_state["assistant_state"]["messages"]), 2)

    def test_destination_itinerary_and_weather_reach_the_assistant(self):
        destination = next(row for row in destination_catalog() if row["name"] == "Pokhara Lakeside")
        journey = catalog_journey(destination, 3, "balanced")
        journey["private_session_token"] = "SESSION-CANARY"
        journey["api_key"] = "KEY-CANARY"
        client, _ = fixture_client()
        weather = client.get_weather(destination["name"])
        state = ConversationState(messages=[
            Message(role="user", content="Explain my itinerary and weather."),
            Message(role="assistant", content="Your application itinerary has three days."),
        ])
        result = ChatResult(message=state.messages[-1].content, state=state, search_performed=False, missing_fields=[])
        with (
            patch("config.settings.GeminiSettings.load", return_value=GeminiSettings(api_key="test-only")),
            patch("app.services.respond_to_chat", return_value=result) as api,
        ):
            app = chatbot()
            app.session_state["assistant_destination"] = destination["name"]
            app.session_state["assistant_context_preferences"] = {"duration": 3, "travel_style": "balanced"}
            app.session_state["assistant_context_journey"] = journey
            app.session_state[f"detail_weather_{destination['destination_id']}"] = weather
            app.run()
            app.chat_input[0].set_value("Explain my itinerary and weather.").run()
            self.assertFalse(app.exception)
            self.assertIn(destination["name"], api.call_args.args[0])
            self.assertEqual(api.call_args.args[1]["preferences"]["duration"], 3)
            supplied = api.call_args.kwargs["travel_context"]
            self.assertEqual(supplied["destination"]["name"], destination["name"])
            self.assertEqual(supplied["itinerary"]["duration"], 3)
            self.assertEqual(supplied["budget"]["currency"], "NPR")
            self.assertEqual(supplied["weather"]["temperature"], 22)
            self.assertNotIn("SESSION-CANARY", str(supplied))
            self.assertNotIn("KEY-CANARY", str(supplied))
            app.button(key="clear_assistant_context").click().run()
            self.assertFalse(app.exception)
            self.assertNotIn("assistant_context_journey", app.session_state.filtered_state)
            app.chat_input[0].set_value("Thanks.").run()
            self.assertEqual(api.call_args.kwargs["travel_context"], {})

    def test_stale_weather_context_omits_current_measurements(self):
        client, _ = fixture_client()
        weather = client.get_weather("Pokhara")
        weather["expires_at"] = weather["observed_at"]
        context = assistant_travel_context("Pokhara Lakeside", weather=weather)
        self.assertEqual(context["weather"]["status"], "stale")
        self.assertNotIn("temperature", context["weather"])
        self.assertNotIn("suitability", context["weather"])

    def test_unexpected_error_and_previous_provider_error_are_sanitized(self):
        with (
            patch("config.settings.GeminiSettings.load", return_value=GeminiSettings(api_key="test-only")),
            patch("app.services.respond_to_chat", side_effect=RuntimeError("SECRET-CANARY")),
        ):
            app = chatbot()
            app.chat_input[0].set_value("Hello").run()
            self.assertFalse(app.exception)
            self.assertEqual(app.error[0].value, UNAVAILABLE_MESSAGE)
            self.assertNotIn("SECRET-CANARY", str(app.session_state.filtered_state))
            app.session_state["assistant_provider"] = "previous provider"
            app.session_state["assistant_error"] = "obsolete provider setup instructions"
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(app.error[0].value, UNAVAILABLE_MESSAGE)


if __name__ == "__main__":
    unittest.main()
