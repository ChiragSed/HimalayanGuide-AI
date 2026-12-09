"""Read destination photographs from catalog metadata, without network requests."""

from __future__ import annotations

import base64
import csv
import json
import mimetypes
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "assets" / "images"
CATALOG_PATH = ROOT / "data" / "destinations.csv"
FALLBACK_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="600" viewBox="0 0 1200 600"><rect width="1200" height="600" fill="#e9efeb"/><path d="M0 600L350 140l210 250L780 70l420 530" fill="#b4c7bb"/><path d="M670 210l110-140 125 158-123-45z" fill="#fff"/></svg>'


@lru_cache(maxsize=4)
def _read_credits(modified: int) -> dict[str, dict[str, Any]]:
    try:
        return json.loads((IMAGE_DIR / "credits.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def photo_credits() -> dict[str, dict[str, Any]]:
    """Keep attribution current when an acquisition run updates the files."""
    try:
        return _read_credits((IMAGE_DIR / "credits.json").stat().st_mtime_ns)
    except OSError:
        return {}


@lru_cache(maxsize=4)
def _catalog_images(modified: int) -> dict[str, dict[str, str]]:
    try:
        with CATALOG_PATH.open(encoding="utf-8-sig", newline="") as source:
            return {row["name"]: row for row in csv.DictReader(source)}
    except (OSError, KeyError, csv.Error):
        return {}


def _safe_image_path(value: str) -> Path | None:
    if not value:
        return None
    try:
        path = (ROOT / value).resolve()
        if (
            path.is_relative_to(IMAGE_DIR.resolve())
            and path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            and 0 < path.stat().st_size <= 12 * 1024 * 1024
        ):
            return path
    except (OSError, ValueError):
        pass
    return None


@lru_cache(maxsize=96)
def _local_uri(path: str, modified: int) -> str:
    """Cache file contents by modification time so refreshed photos are visible."""
    source = Path(path)
    from src.images.image_manager import valid_image

    if not valid_image(source):
        raise ValueError("Invalid destination photograph")
    content = source.read_bytes()
    media = mimetypes.guess_type(source.name)[0] or "image/jpeg"
    return f"data:{media};base64," + base64.b64encode(content).decode("ascii")


def image_uri(key: str) -> str:
    """Resolve a static editorial asset by its attribution key (for the hero)."""
    asset = photo_credits().get(key, {})
    path = _safe_image_path(str(Path("assets/images") / asset.get("file", "")))
    if path:
        try:
            return _local_uri(str(path), path.stat().st_mtime_ns)
        except (OSError, ValueError):
            pass
    return "data:image/svg+xml;base64," + base64.b64encode(
        FALLBACK_SVG.encode()
    ).decode("ascii")


def destination_photo(destination: str | Mapping[str, Any]) -> dict[str, str]:
    """Use image_path from the destination row, falling back to one Nepal scene.

    Older backend callers pass a name or a row without the image columns. Those
    callers resolve the same catalog metadata; no destination-specific mapping
    or network lookup is maintained in the presentation layer.
    """
    supplied = dict(destination) if isinstance(destination, Mapping) else {}
    name = str(supplied.get("name", supplied.get("destination", destination)))
    try:
        catalog_row = _catalog_images(CATALOG_PATH.stat().st_mtime_ns).get(name, {})
    except OSError:
        catalog_row = {}
    record = {**catalog_row, **supplied}
    path = _safe_image_path(str(record.get("image_path") or ""))
    if path:
        try:
            return {
                "uri": _local_uri(str(path), path.stat().st_mtime_ns),
                "alt": f"{name}, Nepal",
                "caption": "",
                "source": str(record.get("image_source") or ""),
                "source_url": str(record.get("image_source_url") or ""),
                "attribution": str(record.get("image_attribution") or ""),
                "license": str(record.get("image_license") or ""),
                "license_url": str(record.get("image_license_url") or ""),
            }
        except (OSError, ValueError):
            pass
    fallback = photo_credits().get("annapurna", {})
    return {
        "uri": image_uri("annapurna"),
        "alt": fallback.get("alt", "Illustration of Nepal's mountains"),
        "caption": "Nepal landscape · destination photo unavailable",
        "source": "Wikimedia Commons" if fallback else "",
        "source_url": fallback.get("source", ""),
        "attribution": fallback.get("artist", ""),
        "license": fallback.get("license", ""),
        "license_url": fallback.get("license_url", ""),
    }
