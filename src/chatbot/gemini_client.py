"""Server-only Gemini client using Google's official Python SDK."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from config.settings import GeminiSettings

Output = TypeVar("Output", bound=BaseModel)
UNAVAILABLE_MESSAGE = "The travel assistant is temporarily unavailable. Please try again."
LOGGER = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You are HimalayanGuide AI Travel Assistant. Help users understand
Nepal destinations, plan trips and itineraries, and understand application
recommendations. Use destination and journey information supplied by the
application. Never invent application-specific values; distinguish general
travel advice from application data. Keep replies concise and useful. The
application's Random Forest recommendation engine alone ranks destinations."""


def _safe_error_message(error: errors.APIError, api_key: str) -> str:
    message = str(getattr(error, "message", "") or "No safe error message returned.")
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    message = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", message)
    return re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED]", message)[:2000]


def _log_api_error(error: errors.APIError, api_key: str) -> None:
    status = getattr(error, "code", None)
    categories = {
        400: "invalid_request",
        401: "authentication",
        403: "permission/API access",
        404: "model_not_found",
        429: "quota/rate limit",
        503: "temporary_service_unavailable",
        504: "temporary_gateway_timeout",
    }
    category = categories.get(status, "server/transient" if status and status >= 500 else type(error).__name__)
    LOGGER.error(
        "Gemini diagnostic failed\nStatus: %s\nType: %s\nMessage: %s",
        status if status is not None else "unavailable",
        category,
        _safe_error_message(error, api_key),
    )


class AssistantError(RuntimeError):
    """Public errors never contain SDK response bodies or credentials."""


class MissingAPIKeyError(AssistantError):
    pass


class InvalidModelResponseError(AssistantError):
    pass


def _gemini_json_schema(value: dict) -> dict:
    unsupported = {"default", "minLength", "maxLength"}
    result = {key: item for key, item in value.items() if key not in unsupported}
    for key in ("$defs", "properties"):
        if key in result:
            result[key] = {
                name: _gemini_json_schema(item) for name, item in result[key].items()
            }
    for key in ("items", "additionalProperties"):
        if isinstance(result.get(key), dict):
            result[key] = _gemini_json_schema(result[key])
    for key in ("anyOf", "oneOf", "prefixItems"):
        if key in result:
            result[key] = [_gemini_json_schema(item) for item in result[key]]
    if result.get("type") == "object" and "properties" in result:
        result["required"] = list(result["properties"])
    return result


class GeminiClient:
    def __init__(
        self, settings: GeminiSettings | None = None, *, sdk_client: Any = None
    ):
        self.settings = settings or GeminiSettings.load()
        self._owns_client = sdk_client is None
        if sdk_client is None:
            if not self.settings.configured:
                raise MissingAPIKeyError(
                    "AI Travel Assistant is not configured yet. "
                    "Add GEMINI_API_KEY to your .env file to enable the travel assistant."
                )
            try:
                sdk_client = genai.Client(
                    api_key=self.settings.api_key,
                    http_options=types.HttpOptions(
                        timeout=int(self.settings.timeout_seconds * 1000),
                        retry_options=types.HttpRetryOptions(
                            attempts=2,
                            initial_delay=0.5,
                            max_delay=2,
                            exp_base=2,
                            jitter=0.2,
                            http_status_codes=[408, 429, 500, 502, 503, 504],
                        ),
                    ),
                )
            except (ValueError, TypeError, OSError) as error:
                LOGGER.error("Gemini client initialization failed (%s)", type(error).__name__)
                raise AssistantError(UNAVAILABLE_MESSAGE) from None
        self._client = sdk_client

    def structured_response(
        self,
        instructions: str,
        payload: dict,
        schema: type[Output],
        *,
        max_output_tokens: int = 1600,
    ) -> Output:
        """Request schema-constrained JSON and validate it before use."""
        try:
            response = self._client.models.generate_content(
                model=self.settings.model,
                contents=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                config=types.GenerateContentConfig(
                    system_instruction=f"{SYSTEM_INSTRUCTION}\n\n{instructions}",
                    response_mime_type="application/json",
                    response_json_schema=_gemini_json_schema(
                        schema.model_json_schema()
                    ),
                    max_output_tokens=max_output_tokens,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            if isinstance(parsed, dict):
                return schema.model_validate(parsed)
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise InvalidModelResponseError(UNAVAILABLE_MESSAGE)
            return schema.model_validate_json(text)
        except AssistantError:
            raise
        except errors.APIError as error:
            _log_api_error(error, self.settings.api_key)
            raise AssistantError(UNAVAILABLE_MESSAGE) from None
        except (ValidationError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
            raise InvalidModelResponseError(UNAVAILABLE_MESSAGE) from None
        except (httpx.HTTPError, TimeoutError, OSError) as error:
            LOGGER.error("Gemini request failed\nStatus: unavailable\nType: %s\nMessage: network or timeout error", type(error).__name__)
            raise AssistantError(UNAVAILABLE_MESSAGE) from None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
