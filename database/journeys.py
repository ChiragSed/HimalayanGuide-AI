"""Anonymous, owner-scoped saved trip snapshots backed by SQLite.

The caller keeps a random UUID for its browser session. This avoids introducing
accounts; the token is a private capability and must not be shared publicly.
Every read and mutation requires that owner, including lookup by journey ID.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping
from uuid import UUID, uuid4

from database.database import (
    DEFAULT_DATABASE_PATH,
    SCHEMA_VERSION,
    get_connection,
    initialize_database,
)

MAX_SNAPSHOT_BYTES = 1_000_000


def _identifier(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a UUID")
    try:
        identifier = UUID(value)
    except ValueError as error:
        raise ValueError(f"{label} must be a UUID") from error
    if identifier.int == 0:
        raise ValueError(f"{label} must be a nonzero UUID")
    return identifier.hex


def _json_object(value: Mapping[str, Any], label: str) -> str:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    try:
        encoded = json.dumps(dict(value), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(
            f"{label} must contain finite, JSON-compatible values"
        ) from error
    if len(encoded.encode("utf-8")) > MAX_SNAPSHOT_BYTES:
        raise ValueError(f"{label} is too large to save")
    return encoded


def _ready(db_path: str | Path) -> None:
    """Initialize/migrate lazily without rewriting the catalog on every read."""
    with get_connection(db_path) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        initialize_database(db_path)


def _record(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    result = dict(row)
    result.pop("owner_id", None)
    result["preferences"] = json.loads(result.pop("preferences_json"))
    result["journey"] = json.loads(result.pop("journey_json"))
    result["is_current"] = bool(result["is_current"])
    return result


def save_journey(
    owner_id: str,
    journey: Mapping[str, Any],
    preferences: Mapping[str, Any],
    *,
    journey_id: str | None = None,
    make_current: bool = True,
    db_path: str | Path = DEFAULT_DATABASE_PATH,
) -> dict[str, Any]:
    """Save or replace one owner's trip and optional current-trip selection.

    ``journey`` uses the presentation service contract: destination,
    recommendation, itinerary, and budget dictionaries. Updating an unknown
    or other owner's journey raises KeyError without changing any selection.
    New saves get a UUID. Reusing the returned ID updates that saved snapshot.
    """
    owner = _identifier(owner_id, "Owner ID")
    identifier = _identifier(journey_id, "Journey ID") if journey_id else uuid4().hex
    if type(make_current) is not bool:
        raise ValueError("make_current must be a boolean")
    journey_json = _json_object(journey, "Journey")
    preferences_json = _json_object(preferences, "Preferences")
    snapshot = json.loads(journey_json)
    for field in ("destination", "recommendation", "itinerary", "budget"):
        if not isinstance(snapshot.get(field), dict):
            raise ValueError(f"Journey must include a {field} object")
    destination = snapshot["destination"]
    destination_id = destination.get("destination_id")
    if type(destination_id) is not int or destination_id < 1:
        raise ValueError("Journey destination must have a valid destination_id")
    duration = snapshot["itinerary"].get("duration")
    if type(duration) is not int or not 1 <= duration <= 90:
        raise ValueError("Journey itinerary duration must be between 1 and 90 days")
    _ready(db_path)
    with get_connection(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        selected = connection.execute(
            "SELECT name FROM Destinations WHERE destination_id = ?", (destination_id,)
        ).fetchone()
        if selected is None:
            raise ValueError("Journey destination is not in the catalog")
        destination_name = selected["name"]
        if destination.get("name") != destination_name or any(
            snapshot[field].get("destination", destination_name) != destination_name
            for field in ("recommendation", "itinerary", "budget")
        ):
            raise ValueError("Journey details must refer to the selected destination")
        title = f"{destination_name} · {duration} days"
        if journey_id is not None:
            existing = connection.execute(
                "SELECT is_current FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
                (owner, identifier),
            ).fetchone()
            if existing is None:
                raise KeyError("Saved journey was not found")
            is_current = make_current or bool(existing["is_current"])
        else:
            is_current = make_current
        if is_current:
            connection.execute(
                "UPDATE Saved_journeys SET is_current = 0 WHERE owner_id = ? AND is_current = 1",
                (owner,),
            )
        if journey_id is None:
            connection.execute(
                "INSERT INTO Saved_journeys (journey_id, owner_id, destination_id, title, "
                "preferences_json, journey_json, is_current) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    owner,
                    destination_id,
                    title,
                    preferences_json,
                    journey_json,
                    int(is_current),
                ),
            )
        else:
            connection.execute(
                "UPDATE Saved_journeys SET destination_id = ?, title = ?, preferences_json = ?, "
                "journey_json = ?, is_current = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
                "WHERE owner_id = ? AND journey_id = ?",
                (
                    destination_id,
                    title,
                    preferences_json,
                    journey_json,
                    int(is_current),
                    owner,
                    identifier,
                ),
            )
        result = _record(
            connection.execute(
                "SELECT * FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
                (owner, identifier),
            ).fetchone()
        )
    assert result is not None
    return result


def list_journeys(
    owner_id: str, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> list[dict[str, Any]]:
    """Return this owner's snapshots, with the current trip first."""
    owner = _identifier(owner_id, "Owner ID")
    _ready(db_path)
    with get_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM Saved_journeys WHERE owner_id = ? "
            "ORDER BY is_current DESC, updated_at DESC, rowid DESC",
            (owner,),
        ).fetchall()
    return [_record(row) for row in rows]


def get_journey(
    owner_id: str, journey_id: str, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> dict[str, Any] | None:
    """Return one saved snapshot; inaccessible and missing IDs both return None."""
    owner = _identifier(owner_id, "Owner ID")
    identifier = _identifier(journey_id, "Journey ID")
    _ready(db_path)
    with get_connection(db_path) as connection:
        return _record(
            connection.execute(
                "SELECT * FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
                (owner, identifier),
            ).fetchone()
        )


def get_current_journey(
    owner_id: str, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> dict[str, Any] | None:
    owner = _identifier(owner_id, "Owner ID")
    _ready(db_path)
    with get_connection(db_path) as connection:
        return _record(
            connection.execute(
                "SELECT * FROM Saved_journeys WHERE owner_id = ? AND is_current = 1",
                (owner,),
            ).fetchone()
        )


def set_current_journey(
    owner_id: str, journey_id: str, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> dict[str, Any]:
    """Atomically select one saved trip, without changing any other owner."""
    owner = _identifier(owner_id, "Owner ID")
    identifier = _identifier(journey_id, "Journey ID")
    _ready(db_path)
    with get_connection(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if (
            connection.execute(
                "SELECT 1 FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
                (owner, identifier),
            ).fetchone()
            is None
        ):
            raise KeyError("Saved journey was not found")
        connection.execute(
            "UPDATE Saved_journeys SET is_current = 0 WHERE owner_id = ?", (owner,)
        )
        connection.execute(
            "UPDATE Saved_journeys SET is_current = 1, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
            "WHERE owner_id = ? AND journey_id = ?",
            (owner, identifier),
        )
        result = _record(
            connection.execute(
                "SELECT * FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
                (owner, identifier),
            ).fetchone()
        )
    assert result is not None
    return result


def delete_journey(
    owner_id: str, journey_id: str, db_path: str | Path = DEFAULT_DATABASE_PATH
) -> bool:
    """Delete a matching owner's snapshot; a missing/inaccessible ID returns False."""
    owner = _identifier(owner_id, "Owner ID")
    identifier = _identifier(journey_id, "Journey ID")
    _ready(db_path)
    with get_connection(db_path) as connection:
        deleted = connection.execute(
            "DELETE FROM Saved_journeys WHERE owner_id = ? AND journey_id = ?",
            (owner, identifier),
        ).rowcount
    return deleted == 1
