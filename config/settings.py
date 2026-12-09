"""Read server-side settings without mutating the process environment."""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


@dataclass(frozen=True)
class GeminiSettings:
    api_key: str = field(default="", repr=False)
    model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = 30.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key.strip()) and self.api_key.strip() not in {
            "your_gemini_api_key",
            "replace-me",
        }

    @classmethod
    def load(
        cls,
        env_path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ):
        values = dotenv_values(env_path or PROJECT_ROOT / ".env", interpolate=False)
        environment = os.environ if environ is None else environ

        def setting(name, default):
            return str(environment.get(name, values.get(name) or default)).strip()

        try:
            timeout = float(setting("GEMINI_TIMEOUT_SECONDS", "30"))
        except (TypeError, ValueError):
            raise ValueError(
                "GEMINI_TIMEOUT_SECONDS must be a number from 1 to 120."
            ) from None
        if not math.isfinite(timeout) or not 1 <= timeout <= 120:
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be a number from 1 to 120.")
        model = setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        if not model or len(model) > 150:
            raise ValueError(
                "Set GEMINI_MODEL to a Gemini model that supports structured outputs."
            )
        return cls(
            api_key=setting("GEMINI_API_KEY", ""), model=model, timeout_seconds=timeout
        )


@dataclass(frozen=True)
class WeatherSettings:
    """Open-Meteo request settings, read independently of assistant settings."""

    timeout_seconds: float = 8.0

    @classmethod
    def load(
        cls,
        env_path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ):
        values = dotenv_values(env_path or PROJECT_ROOT / ".env", interpolate=False)
        environment = os.environ if environ is None else environ
        try:
            timeout = float(
                environment.get(
                    "WEATHER_TIMEOUT_SECONDS",
                    values.get("WEATHER_TIMEOUT_SECONDS") or "8",
                )
            )
        except (TypeError, ValueError):
            raise ValueError(
                "WEATHER_TIMEOUT_SECONDS must be a number from 1 to 30."
            ) from None
        if not math.isfinite(timeout) or not 1 <= timeout <= 30:
            raise ValueError("WEATHER_TIMEOUT_SECONDS must be a number from 1 to 30.")
        return cls(timeout_seconds=timeout)


@dataclass(frozen=True)
class RoutingSettings:
    """HeiGIT credentials stay on the server and are omitted from repr output."""

    api_key: str = field(default="", repr=False)
    profile: str = "driving-car"
    timeout_seconds: float = 12.0

    def __post_init__(self):
        if not isinstance(self.api_key, str):
            raise ValueError("HEIGIT_API_KEY must be a string.")
        if self.profile not in {"driving-car", "foot-walking"}:
            raise ValueError("ROUTING_PROFILE must be driving-car or foot-walking.")
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 30
        ):
            raise ValueError("ROUTING_TIMEOUT_SECONDS must be a number from 1 to 30.")

    @property
    def configured(self) -> bool:
        return bool(self.api_key.strip()) and self.api_key.strip().lower() not in {
            "your_heigit_api_key", "replace-me", "your_api_key_here",
        }

    @classmethod
    def load(
        cls,
        env_path: str | Path | None = None,
        *,
        environ: Mapping[str, str] | None = None,
    ):
        values = dotenv_values(env_path or PROJECT_ROOT / ".env", interpolate=False)
        environment = os.environ if environ is None else environ

        def setting(name, default):
            return str(environment.get(name, values.get(name) or default)).strip()

        try:
            timeout = float(setting("ROUTING_TIMEOUT_SECONDS", "12"))
        except (TypeError, ValueError):
            raise ValueError(
                "ROUTING_TIMEOUT_SECONDS must be a number from 1 to 30."
            ) from None
        return cls(
            api_key=setting("HEIGIT_API_KEY", ""),
            profile=setting("ROUTING_PROFILE", "driving-car"),
            timeout_seconds=timeout,
        )
