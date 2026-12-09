"""Validated destination imports and transactional SQLite access.

Run ``python -m database.database`` from the repository root to initialize
and seed the local database. This module requires only the standard library.
Importing the module performs no filesystem or database operations.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Iterator
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "database" / "himalayanguide.db"
DEFAULT_DESTINATIONS_PATH = PROJECT_ROOT / "data" / "destinations.csv"
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SCHEMA_VERSION = 2

REQUIRED_DESTINATION_COLUMNS = (
    "destination_id",
    "name",
    "region",
    "category",
    "description",
    "activities",
    "difficulty",
    "cost_level",
    "best_season",
    "recommended_days",
    "latitude",
    "longitude",
    "image_url",
)
IMAGE_COLUMNS = (
    "image_path",
    "image_source",
    "image_source_url",
    "image_attribution",
    "image_license",
    "image_license_url",
)
DESTINATION_COLUMNS = REQUIRED_DESTINATION_COLUMNS + IMAGE_COLUMNS
CATEGORIES = frozenset(
    {
        "Trekking",
        "Adventure",
        "Wildlife",
        "Culture",
        "Religious",
        "Nature",
        "Family",
        "Luxury",
    }
)
REGIONS = frozenset(
    {"Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpaschim"}
)
DIFFICULTIES = frozenset({"easy", "moderate", "challenging"})
COST_LEVELS = frozenset({"low", "medium", "high"})
SEASON_ORDER = ("spring", "summer", "autumn", "winter")
SEASONS = frozenset(SEASON_ORDER)
TABLES = (
    "Users",
    "Destinations",
    "Preferences",
    "Recommendations",
    "Weather",
    "Routes",
    "Chat_history",
    "Saved_journeys",
)


class DatasetValidationError(ValueError):
    """A destination CSV violates the documented data contract."""


def _tokens(value: str, field: str) -> list[str]:
    tokens = [token.strip() for token in value.split(";")]
    if any(not token for token in tokens) or len(tokens) != len(set(tokens)):
        raise ValueError(
            f"{field} must contain nonempty, unique semicolon-separated values"
        )
    return tokens


def load_destinations(
    csv_path: str | Path = DEFAULT_DESTINATIONS_PATH,
) -> list[dict[str, Any]]:
    """Read and validate the entire CSV before allowing any database writes.

    The original 13 columns are required; image metadata columns are optional.
    Missing image metadata is returned as empty strings so legacy catalogs
    and catalogs enriched with licensed photographs share one interface.
    A UTF-8 BOM from spreadsheet exports is accepted.
    """
    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        if (
            len(headers) != len(set(headers))
            or not set(REQUIRED_DESTINATION_COLUMNS) <= set(headers)
            or not set(headers) <= set(DESTINATION_COLUMNS)
        ):
            raise DatasetValidationError(
                f"Expected required columns: {', '.join(REQUIRED_DESTINATION_COLUMNS)}; "
                f"optional columns: {', '.join(IMAGE_COLUMNS)}"
            )
        for row in reader:
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("row has missing or extra columns")
                record: dict[str, Any] = {
                    key: value.strip() for key, value in row.items()
                }
                for field in IMAGE_COLUMNS:
                    record.setdefault(field, "")
                for field in REQUIRED_DESTINATION_COLUMNS:
                    if field != "image_url" and not record[field]:
                        raise ValueError(f"{field} is required")
                for field, allowed in (
                    ("category", CATEGORIES),
                    ("region", REGIONS),
                    ("difficulty", DIFFICULTIES),
                    ("cost_level", COST_LEVELS),
                ):
                    if record[field] not in allowed:
                        raise ValueError(
                            f"{field} must be one of {', '.join(sorted(allowed))}"
                        )
                for field, lower, upper in (
                    ("destination_id", 1, 2147483647),
                    ("recommended_days", 1, 90),
                ):
                    value = int(record[field])
                    if not lower <= value <= upper:
                        raise ValueError(f"{field} must be between {lower} and {upper}")
                    record[field] = value
                for field, lower, upper in (
                    ("latitude", 26.0, 31.0),
                    ("longitude", 80.0, 89.0),
                ):
                    value = float(record[field])
                    if not math.isfinite(value) or not lower <= value <= upper:
                        raise ValueError(
                            f"{field} must be finite and inside Nepal's bounding box ({lower}..{upper})"
                        )
                    record[field] = value
                activities = _tokens(record["activities"], "activities")
                if any(activity != activity.lower() for activity in activities):
                    raise ValueError("activities must be lowercase tags")
                record["activities"] = ";".join(activities)
                seasons = _tokens(record["best_season"], "best_season")
                if not set(seasons) <= SEASONS:
                    raise ValueError("best_season contains an unknown season")
                record["best_season"] = ";".join(
                    season for season in SEASON_ORDER if season in seasons
                )
                for field in ("image_url", "image_source_url", "image_license_url"):
                    if record[field]:
                        url = urlsplit(record[field])
                        if (
                            url.scheme != "https"
                            or not url.hostname
                            or url.username
                            or url.password
                            or any(character.isspace() for character in record[field])
                        ):
                            raise ValueError(
                                f"{field} must be an HTTPS URL without credentials or whitespace"
                            )
                if record["image_path"]:
                    local_image = PurePosixPath(record["image_path"])
                    if (
                        local_image.is_absolute()
                        or ".." in local_image.parts
                        or "\\" in record["image_path"]
                        or local_image.parts[:2] != ("assets", "images")
                        or local_image.suffix.lower()
                        not in {".jpg", ".jpeg", ".png", ".webp"}
                    ):
                        raise ValueError(
                            "image_path must be a relative photo path inside assets/images"
                        )
                if record["destination_id"] in seen_ids:
                    raise ValueError("duplicate destination_id")
                if record["name"].casefold() in seen_names:
                    raise ValueError("duplicate destination name")
                seen_ids.add(record["destination_id"])
                seen_names.add(record["name"].casefold())
                records.append(record)
            except ValueError as error:
                raise DatasetValidationError(
                    f"{csv_path}, line {reader.line_num}: {error}"
                ) from error
    if not records:
        raise DatasetValidationError(
            "The destination dataset must contain at least one row"
        )
    return records


@contextmanager
def get_connection(
    db_path: str | Path = DEFAULT_DATABASE_PATH,
) -> Iterator[sqlite3.Connection]:
    """Open one connection per operation; commit on success, roll back on error.

    Foreign keys and a five-second busy timeout are enabled on every connection.
    Connections are closed even if the caller raises. No shared Streamlit-thread
    connection is retained. Use initialize_database() before querying a new DB.
    """
    path = Path(db_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5.0)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            yield connection
    finally:
        connection.close()


def _upsert_destinations(
    connection: sqlite3.Connection, records: list[dict[str, Any]]
) -> None:
    # Identifiers come solely from our constant column contract; values are bound.
    columns = ", ".join(DESTINATION_COLUMNS)
    placeholders = ", ".join(f":{column}" for column in DESTINATION_COLUMNS)
    updates = ", ".join(
        f"{column} = excluded.{column}" for column in DESTINATION_COLUMNS[1:]
    )
    changed = " OR ".join(
        f"Destinations.{column} IS NOT excluded.{column}"
        for column in DESTINATION_COLUMNS[1:]
    )
    connection.executemany(
        f"INSERT INTO Destinations ({columns}) VALUES ({placeholders}) "
        f"ON CONFLICT(destination_id) DO UPDATE SET {updates}, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        f"WHERE {changed}",
        records,
    )


def initialize_database(
    db_path: str | Path = DEFAULT_DATABASE_PATH,
    csv_path: str | Path | None = DEFAULT_DESTINATIONS_PATH,
) -> int:
    """Create schema and upsert the seed catalog in a single transaction.

    Pass csv_path=None for schema only. Returns the number of validated source
    rows, not the number of inserts. Existing destination IDs are updated in
    place, preserving references and creation timestamps. Unlisted rows and
    all user data remain untouched. Version 1 is migrated in place; incompatible
    newer schema versions are rejected.
    """
    if sqlite3.sqlite_version_info < (3, 37, 0):
        raise RuntimeError("SQLite 3.37 or newer is required for STRICT tables")
    records = load_destinations(csv_path) if csv_path is not None else []
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_connection(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1, SCHEMA_VERSION):
            raise RuntimeError(
                f"Unsupported schema version {version}; expected {SCHEMA_VERSION}"
            )
        if version == 0:
            existing = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if existing:
                raise RuntimeError(
                    "Refusing to initialize an unversioned database that already contains tables"
                )
        if version == 1:
            for column in IMAGE_COLUMNS:
                connection.execute(
                    f"ALTER TABLE Destinations ADD COLUMN {column} TEXT NOT NULL DEFAULT ''"
                )
        if version < SCHEMA_VERSION:
            # executescript() would commit BEGIN; execute statements separately
            # so schema creation and data imports roll back together on failure.
            statement = ""
            for line in schema.splitlines(keepends=True):
                statement += line
                if sqlite3.complete_statement(statement):
                    connection.execute(statement)
                    statement = ""
            if statement.strip():
                raise RuntimeError("schema.sql ends with an incomplete SQL statement")
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        _upsert_destinations(connection, records)
    return len(records)


def import_destinations(
    csv_path: str | Path = DEFAULT_DESTINATIONS_PATH,
    db_path: str | Path = DEFAULT_DATABASE_PATH,
) -> int:
    """Validate and atomically upsert a catalog into an initialized database."""
    records = load_destinations(csv_path)
    with get_connection(db_path) as connection:
        if connection.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
            raise RuntimeError("Initialize the database before importing destinations")
        _upsert_destinations(connection, records)
    return len(records)


def get_destination(
    destination_id: int, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> dict[str, Any] | None:
    """Return one destination, or None if its stable ID does not exist."""
    with get_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM Destinations WHERE destination_id = ?", (destination_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def list_destinations(
    db_path: str | Path = DEFAULT_DATABASE_PATH,
    *,
    category: str | None = None,
    region: str | None = None,
    difficulty: str | None = None,
    cost_level: str | None = None,
    season: str | None = None,
    max_days: int | None = None,
    search: str | None = None,
) -> list[dict[str, Any]]:
    """Return alphabetically sorted destinations matching all supplied filters.

    Search is a literal substring (including %, _ and quote characters).
    Semicolon-delimited activities and seasons remain strings, as in the CSV.
    """
    clauses: list[str] = []
    parameters: list[Any] = []
    for field, value, allowed in (
        ("category", category, CATEGORIES),
        ("region", region, REGIONS),
        ("difficulty", difficulty, DIFFICULTIES),
        ("cost_level", cost_level, COST_LEVELS),
    ):
        if value is not None:
            if value not in allowed:
                raise ValueError(f"Invalid {field}: {value}")
            clauses.append(f"{field} = ?")
            parameters.append(value)
    if season is not None:
        if season not in SEASONS:
            raise ValueError(f"Invalid season: {season}")
        clauses.append("instr(';' || best_season || ';', ?) > 0")
        parameters.append(f";{season};")
    if max_days is not None:
        if type(max_days) is not int or not 1 <= max_days <= 90:
            raise ValueError("max_days must be an integer between 1 and 90")
        clauses.append("recommended_days <= ?")
        parameters.append(max_days)
    if search is not None and search.strip():
        clauses.append(
            "(instr(lower(name), lower(?)) > 0 OR instr(lower(description), lower(?)) > 0)"
        )
        parameters.extend((search.strip(), search.strip()))
    sql = "SELECT * FROM Destinations"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY name COLLATE NOCASE, destination_id"
    with get_connection(db_path) as connection:
        return [dict(row) for row in connection.execute(sql, parameters).fetchall()]


def database_summary(db_path: str | Path = DEFAULT_DATABASE_PATH) -> dict[str, Any]:
    """Return row counts, category coverage, and database integrity results."""
    with get_connection(db_path) as connection:
        return {
            "database": str(Path(db_path).expanduser().resolve()),
            "schema_version": connection.execute("PRAGMA user_version").fetchone()[0],
            "tables": {
                table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[
                    0
                ]
                for table in TABLES
            },
            "categories": dict(
                connection.execute(
                    "SELECT category, COUNT(*) FROM Destinations GROUP BY category ORDER BY category"
                )
            ),
            "regions": dict(
                connection.execute(
                    "SELECT region, COUNT(*) FROM Destinations GROUP BY region ORDER BY region"
                )
            ),
            "integrity_check": [
                row[0] for row in connection.execute("PRAGMA integrity_check")
            ],
            "foreign_key_violations": [
                tuple(row) for row in connection.execute("PRAGMA foreign_key_check")
            ],
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize and seed HimalayanGuide AI's SQLite database."
    )
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DATABASE_PATH, help="SQLite output path"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_DESTINATIONS_PATH,
        help="Destination CSV to import",
    )
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="Create tables without importing destinations",
    )
    args = parser.parse_args()
    try:
        imported = initialize_database(args.db, None if args.schema_only else args.csv)
        print(
            json.dumps(
                {"validated_source_rows": imported, **database_summary(args.db)},
                indent=2,
            )
        )
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as error:
        parser.exit(1, f"Database initialization failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
