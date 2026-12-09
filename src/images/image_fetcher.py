"""Search Wikimedia Commons and download bounded, licensed photo candidates.

This module is an offline maintenance tool. Normal application navigation never
performs searches or downloads. Metadata comes from MediaWiki's imageinfo API.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
import re
import time
import unicodedata
from urllib.parse import urlparse

import httpx

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "HimalayanGuideAI/1.0 (Nepal destination photo maintenance; Wikimedia Commons)"
)
MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024
GENERIC_WORDS = {
    "nepal",
    "the",
    "and",
    "at",
    "of",
    "in",
    "national",
    "park",
    "wildlife",
    "reserve",
    "temple",
    "monastery",
    "valley",
    "trek",
    "circuit",
    "lakeside",
    "river",
    "lake",
    "lakes",
    "hills",
    "hill",
    "botanical",
    "garden",
}


class ImageFetchError(RuntimeError):
    """A provider, image, or metadata failure with no sensitive response body."""


class _PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain_text(value: str) -> str:
    parser = _PlainText()
    parser.feed(str(value or ""))
    return " ".join(unescape(" ".join(parser.parts)).split())


def words(value: str) -> set[str]:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def usable_license(name: str, url: str) -> bool:
    """Accept a known reusable license only when metadata supplies its URL."""
    normalized = " ".join(plain_text(name).lower().split())
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in {
        "creativecommons.org",
        "www.creativecommons.org",
    }:
        return False
    if re.search(
        r"\b(?:nc|nd|noncommercial|non-commercial|no derivatives)\b", normalized
    ):
        return False
    path = parsed.path.lower()
    if re.fullmatch(r"/licenses/by(?:-sa)?/[1-4]\.0(?:/[^/]*)?/?", path):
        return normalized.startswith(("cc by", "creative commons attribution"))
    return path.startswith(
        ("/publicdomain/zero/1.0", "/publicdomain/mark/1.0")
    ) and normalized in {"cc0", "cc0 1.0", "public domain", "public domain mark", "pdm"}


def source_is_commons(url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and parsed.hostname == "commons.wikimedia.org"
        and parsed.path.startswith("/wiki/File:")
    )


def location_relevance(destination: str, title: str, description: str = "") -> float:
    """Require distinctive location terms, favouring the photograph's own title."""
    distinctive = words(destination) - GENERIC_WORDS
    if not distinctive:
        return 0.0
    title_matches = len(distinctive & words(title)) / len(distinctive)
    context_matches = len(distinctive & words(f"{title} {description}")) / len(
        distinctive
    )
    if context_matches < 0.75 or title_matches < 0.5:
        return 0.0
    return 0.65 * title_matches + 0.35 * context_matches


def search_queries(destination: str) -> list[str]:
    name = " ".join(destination.split())
    simpler = re.sub(
        r"\b(?:Trek|Circuit|Valley|National Park|Wildlife Reserve|Lakeside|at Charaudi)\b",
        "",
        name,
        flags=re.IGNORECASE,
    ).strip()
    queries = [f'"{name}" Nepal', f"{name} Nepal"]
    if simpler and simpler != name:
        queries.append(f"{simpler} Nepal landscape")
    queries.append(
        f"{name} Nepal temple" if "temple" not in name.lower() else f"{name} Nepal view"
    )
    return list(dict.fromkeys(queries))


@dataclass(frozen=True)
class PhotoCandidate:
    title: str
    download_url: str
    source_url: str
    artist: str
    license: str
    license_url: str
    width: int
    height: int
    description: str
    sha1: str
    score: float


def parse_candidate(page: dict, destination: str) -> PhotoCandidate | None:
    info = next(iter(page.get("imageinfo", [])), {})
    if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
        return None
    metadata = info.get("extmetadata") or {}

    def field(key):
        return plain_text(metadata.get(key, {}).get("value", ""))

    title = str(page.get("title", "")).removeprefix("File:")
    description = field("ImageDescription")
    labels = f"{title} {field('Categories')}".lower()
    if re.search(
        r"\b(?:watermarked|watermark|logo|locator|diagram|drawing|flag|map|painting|portrait|selfie|team|participants|photowalk|army|abandoned|railways|signboard)\b|on the road to",
        labels,
    ):
        return None
    relevance = location_relevance(destination, title, description)
    license_name, license_url = field("LicenseShortName"), field("LicenseUrl")
    if license_url.startswith("http://creativecommons.org/"):
        license_url = "https://" + license_url.removeprefix("http://")
    artist = field("Artist")
    source = str(info.get("descriptionurl", ""))
    if (
        not relevance
        or not artist
        or not usable_license(license_name, license_url)
        or not source_is_commons(source)
    ):
        return None
    width, height = int(info.get("width", 0)), int(info.get("height", 0))
    if width < 800 or height < 400 or width * height > 80_000_000:
        return None
    download = str(info.get("thumburl") or info.get("url") or "")
    parsed = urlparse(download)
    if parsed.scheme != "https" or parsed.hostname not in {
        "upload.wikimedia.org",
        "thumb.wikimedia.org",
    }:
        return None
    scenic = len(
        words(title)
        & {
            "panorama",
            "panoramic",
            "landscape",
            "view",
            "temple",
            "stupa",
            "monastery",
            "mountains",
            "lake",
            "wetlands",
            "forest",
        }
    )
    score = (
        relevance * 100
        + (12 if width >= height else 0)
        + min(width / 1200, 2) * 5
        + min(scenic, 3) * 8
    )
    return PhotoCandidate(
        title,
        download,
        source,
        artist,
        license_name,
        license_url,
        width,
        height,
        description,
        str(info.get("sha1", "")),
        score,
    )


class WikimediaPhotoFetcher:
    """A bounded, injectable client; only official Wikimedia hosts are used."""

    def __init__(
        self, *, client=None, timeout: float = 20, retries: int = 3, delay: float = 2.0
    ):
        self.client = client or httpx.Client(
            timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=False
        )
        self._owns_client = client is None
        self.retries = max(0, min(retries, 3))
        self.delay = max(0, delay)
        self._last_request = 0.0

    def close(self):
        if self._owns_client:
            self.client.close()

    def _get(self, url, *, params=None, maximum=MAX_DOWNLOAD_BYTES):
        for attempt in range(self.retries + 1):
            remaining = self.delay - (time.monotonic() - self._last_request)
            if remaining > 0:
                time.sleep(remaining)
            self._last_request = time.monotonic()
            retry_delay = min(2**attempt, 4)
            try:
                with self.client.stream("GET", url, params=params) as response:
                    response.raise_for_status()
                    chunks, size = [], 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > maximum:
                            raise ImageFetchError(
                                "Image response exceeds the download limit."
                            )
                        chunks.append(chunk)
                    return b"".join(chunks)
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in {429, 500, 502, 503, 504} or attempt == self.retries:
                    raise ImageFetchError(
                        f"Wikimedia returned HTTP {status}."
                    ) from None
                try:
                    retry_delay = max(
                        retry_delay,
                        min(
                            float(
                                exc.response.headers.get(
                                    "Retry-After", 20 if status == 429 else 2
                                )
                            ),
                            45,
                        ),
                    )
                except ValueError:
                    retry_delay = 20
            except httpx.RequestError:
                if attempt == self.retries:
                    raise ImageFetchError(
                        "Wikimedia could not be reached; check the network and retry."
                    ) from None
            time.sleep(retry_delay)
        raise ImageFetchError("Wikimedia request failed.")

    def search(self, query: str, destination: str) -> list[PhotoCandidate]:
        import json

        body = self._get(
            COMMONS_API,
            params={
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url|size|mime|sha1|extmetadata",
                "iiurlwidth": 1600,
                "iiextmetadatalanguage": "en",
                "maxlag": 5,
            },
            maximum=2 * 1024 * 1024,
        )
        try:
            payload = json.loads(body)
            if "error" in payload:
                raise ImageFetchError("Wikimedia search is temporarily unavailable.")
            candidates = [
                parse_candidate(page, destination)
                for page in payload.get("query", {}).get("pages", [])
            ]
        except (ValueError, TypeError, AttributeError):
            raise ImageFetchError(
                "Wikimedia returned invalid image metadata."
            ) from None
        time.sleep(self.delay)
        return sorted(
            (item for item in candidates if item),
            key=lambda item: item.score,
            reverse=True,
        )

    def download(self, candidate: PhotoCandidate) -> bytes:
        return self._get(candidate.download_url)
