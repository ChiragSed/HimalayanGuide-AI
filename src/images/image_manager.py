"""Validate local photos, preserve attribution, and atomically enrich the CSV."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from typing import Mapping

from PIL import Image, ImageOps, UnidentifiedImageError

from .image_fetcher import (
    ImageFetchError,
    WikimediaPhotoFetcher,
    location_relevance,
    search_queries,
    source_is_commons,
    usable_license,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FALLBACK_IMAGE = "assets/images/annapurna.jpg"
IMAGE_FIELDS = (
    "image_path",
    "image_source",
    "image_source_url",
    "image_attribution",
    "image_license",
    "image_license_url",
)


def slugify(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:100]
    return slug or "destination"


def _safe_image_path(value, root: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = (root / value).resolve()
    if path.is_relative_to(
        (root / "assets" / "images").resolve()
    ) and path.suffix.lower() in {".jpg", ".jpeg", ".webp", ".png"}:
        return path
    return None


def valid_image(path: Path | None) -> bool:
    try:
        if path is None or not path.is_file() or path.stat().st_size > 15 * 1024 * 1024:
            return False
        with Image.open(path) as photo:
            if (
                photo.width < 800
                or photo.height < 400
                or photo.width * photo.height > 80_000_000
            ):
                return False
            photo.verify()
        return True
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return False


def resolve_image_path(record: Mapping, *, root: Path = PROJECT_ROOT) -> Path | None:
    """Resolve a destination photo inside the image directory, then one fallback."""
    root = Path(root).resolve()
    candidate = _safe_image_path(record.get("image_path"), root)
    if valid_image(candidate):
        return candidate
    fallback = root / FALLBACK_IMAGE
    return fallback if valid_image(fallback) else None


def image_details(record: Mapping) -> dict[str, str]:
    """Only return fields supplied by actual dataset metadata; never invent credits."""
    return {
        field: value.strip()
        for field in IMAGE_FIELDS
        if isinstance((value := record.get(field)), str) and value.strip()
    }


def _has_metadata(record: Mapping) -> bool:
    return (
        record.get("image_source") == "Wikimedia Commons"
        and bool(record.get("image_attribution"))
        and source_is_commons(record.get("image_source_url", ""))
        and usable_license(
            record.get("image_license", ""), record.get("image_license_url", "")
        )
    )


def _atomic_write(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".image-", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(content)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _jpeg_bytes(content: bytes) -> bytes:
    try:
        with Image.open(BytesIO(content)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise ImageFetchError("Unsupported photograph format.")
            if (
                source.width < 800
                or source.height < 400
                or source.width * source.height > 80_000_000
            ):
                raise ImageFetchError("Photograph dimensions are unsuitable.")
            source.load()
            photo = ImageOps.exif_transpose(source).convert("RGB")
            photo.thumbnail((1800, 1400), Image.Resampling.LANCZOS)
            output = BytesIO()
            photo.save(output, format="JPEG", quality=86, optimize=True)
            return output.getvalue()
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        raise ImageFetchError("Downloaded content is not a valid photograph.") from None


class DestinationImageManager:
    """Acquire each missing photo independently and preserve every existing column."""

    def __init__(self, *, root=PROJECT_ROOT, csv_path=None, fetcher=None):
        self.root = Path(root).resolve()
        self.csv_path = Path(
            csv_path or self.root / "data" / "destinations.csv"
        ).resolve()
        self.image_dir = self.root / "assets" / "images"
        self.credits_path = self.image_dir / "credits.json"
        self.fetcher = fetcher

    def _load_credits(self):
        if not self.credits_path.exists():
            return {}
        try:
            credits = json.loads(self.credits_path.read_text(encoding="utf-8"))
            if not isinstance(credits, dict):
                raise ValueError
            return credits
        except (ValueError, OSError):
            raise ValueError(
                "Photo credits are unreadable; repair credits.json before downloading."
            ) from None

    def _reuse(self, row, credits, used):
        matches = []
        for key, credit in credits.items():
            if not isinstance(credit, dict):
                continue
            if credit.get("review_status") == "rejected":
                continue
            source = credit.get("source", "")
            if source in used:
                continue
            fields = {
                "image_path": "assets/images/" + str(credit.get("file", "")),
                "image_source": "Wikimedia Commons",
                "image_source_url": source,
                "image_attribution": credit.get("artist", ""),
                "image_license": credit.get("license", ""),
                "image_license_url": credit.get("license_url", ""),
            }
            relevance = location_relevance(
                row["name"], f"{key} {credit.get('alt', '')}", source
            )
            if (
                relevance
                and _has_metadata(fields)
                and valid_image(_safe_image_path(fields["image_path"], self.root))
            ):
                matches.append((relevance, fields))
        return max(matches, key=lambda item: item[0])[1] if matches else None

    def run(self, *, names=None, limit=None, offline=False, progress=None) -> dict:
        """Run once; safe reruns reuse local data and never perform runtime searches.

        ``offline`` links existing credited assets only. A global provider outage
        opens a circuit after three failures so sixty destinations don't repeat
        the same network timeout. Subsequent runs retry missing destinations.
        """
        original = self.csv_path.read_bytes()
        reader = csv.DictReader(StringIO(original.decode("utf-8-sig")))
        fields = list(reader.fieldnames or [])
        rows = list(reader)
        if not {"name", "destination_id"}.issubset(fields) or any(
            not row.get("name", "").strip() for row in rows
        ):
            raise ValueError(
                "Destination CSV needs a name and destination_id for every destination."
            )
        if len({row["destination_id"] for row in rows}) != len(rows):
            raise ValueError("Destination IDs must be unique.")
        credits = self._load_credits()
        rejected = {
            credit.get("source")
            for credit in credits.values()
            if isinstance(credit, dict) and credit.get("review_status") == "rejected"
        }
        used = {
            row.get("image_source_url")
            for row in rows
            if _has_metadata(row)
            and valid_image(_safe_image_path(row.get("image_path"), self.root))
        }
        used_hashes = {
            credit.get("sha256")
            for credit in credits.values()
            if isinstance(credit, dict) and credit.get("sha256")
        }
        for credit in credits.values():
            if isinstance(credit, dict):
                existing = _safe_image_path(
                    "assets/images/" + str(credit.get("file", "")), self.root
                )
                if existing and existing.is_file():
                    used_hashes.add(hashlib.sha256(existing.read_bytes()).hexdigest())
        report = {
            "total": len(rows),
            "already_available": 0,
            "downloaded": 0,
            "reused": 0,
            "failed": 0,
            "skipped": 0,
            "failures": [],
        }
        selected = {name.casefold() for name in names} if names else None
        fetcher = self.fetcher or WikimediaPhotoFetcher()
        changed = False
        network_failures = 0
        attempted = 0
        try:
            for row in rows:
                if selected and row["name"].casefold() not in selected:
                    report["skipped"] += 1
                    continue
                if row.get("image_source_url") in rejected:
                    row.update({field: "" for field in IMAGE_FIELDS})
                    changed = True
                if _has_metadata(row) and valid_image(
                    _safe_image_path(row.get("image_path"), self.root)
                ):
                    report["already_available"] += 1
                    continue
                if limit is not None and attempted >= limit:
                    report["skipped"] += 1
                    continue
                attempted += 1
                reused = self._reuse(row, credits, used)
                if reused:
                    row.update(reused)
                    used.add(reused["image_source_url"])
                    report["reused"] += 1
                    changed = True
                    if progress:
                        progress(row["name"], "reused")
                    continue
                error = (
                    "No licensed, relevant photograph found after alternative searches."
                )
                found = False
                if offline or network_failures >= 3:
                    error = (
                        "Offline mode: no matching local photo."
                        if offline
                        else "Wikimedia unavailable; skipped after repeated provider failures."
                    )
                else:
                    seen_candidates = set()
                    downloads = 0
                    for query in search_queries(row["name"]):
                        try:
                            candidates = fetcher.search(query, row["name"])
                            network_failures = 0
                        except ImageFetchError as exc:
                            error = str(exc)
                            network_failures += 1
                            break
                        for candidate in candidates:
                            if (
                                candidate.source_url in used
                                or candidate.source_url in seen_candidates
                                or candidate.source_url in rejected
                            ):
                                continue
                            seen_candidates.add(candidate.source_url)
                            downloads += 1
                            if downloads > 6:
                                break
                            try:
                                content = _jpeg_bytes(fetcher.download(candidate))
                                fingerprint = hashlib.sha256(content).hexdigest()
                                if fingerprint in used_hashes:
                                    error = "Duplicate photograph skipped."
                                    continue
                                slug = slugify(row["name"])
                                filename = f"{slug}.jpg"
                                path = self.image_dir / filename
                                # A slug collision must not overwrite another destination's photo.
                                previous = credits.get(slug, {})
                                if path.exists() and previous.get("source") not in {
                                    None,
                                    candidate.source_url,
                                }:
                                    slug = f"{slug}_{slugify(row['destination_id'])}"
                                    filename = f"{slug}.jpg"
                                    path = self.image_dir / filename
                                _atomic_write(path, content)
                                credit = {
                                    "file": filename,
                                    "alt": f"{row['name']}, Nepal",
                                    "artist": candidate.artist,
                                    "license": candidate.license,
                                    "license_url": candidate.license_url,
                                    "source": candidate.source_url,
                                    "download_url": candidate.download_url,
                                    "title": candidate.title,
                                    "description": candidate.description,
                                    "sha256": fingerprint,
                                    "commons_sha1": candidate.sha1,
                                    "changes": "Resized to at most 1800 x 1400 pixels, orientation normalized, converted to JPEG; display may crop.",
                                    "retrieved_on": datetime.now(timezone.utc)
                                    .date()
                                    .isoformat(),
                                }
                                credits[slug] = credit
                                _atomic_write(
                                    self.credits_path,
                                    (
                                        json.dumps(
                                            credits, indent=2, ensure_ascii=False
                                        )
                                        + "\n"
                                    ).encode(),
                                )
                                row.update(
                                    {
                                        "image_path": f"assets/images/{filename}",
                                        "image_source": "Wikimedia Commons",
                                        "image_source_url": candidate.source_url,
                                        "image_attribution": candidate.artist,
                                        "image_license": candidate.license,
                                        "image_license_url": candidate.license_url,
                                    }
                                )
                                used.add(candidate.source_url)
                                used_hashes.add(fingerprint)
                                report["downloaded"] += 1
                                changed = found = True
                                break
                            except (ImageFetchError, OSError) as exc:
                                error = str(exc)
                        if found or downloads >= 6:
                            break
                if not found:
                    report["failed"] += 1
                    report["failures"].append(
                        {"destination": row["name"], "reason": error}
                    )
                if progress:
                    progress(row["name"], "downloaded" if found else "unavailable")
        finally:
            if self.fetcher is None:
                fetcher.close()
        expanded_fields = fields + [
            field for field in IMAGE_FIELDS if field not in fields
        ]
        if changed or expanded_fields != fields:
            if self.csv_path.read_bytes() != original:
                raise RuntimeError(
                    "Destination CSV changed during download; rerun to merge safely. Downloaded photos remain available."
                )
            output = StringIO(newline="")
            writer = csv.DictWriter(
                output, fieldnames=expanded_fields, lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
            _atomic_write(self.csv_path, output.getvalue().encode("utf-8"))
        return report
