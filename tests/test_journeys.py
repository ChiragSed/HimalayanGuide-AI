"""Saved-trip isolation, atomic updates, migrations, and image metadata imports."""

from __future__ import annotations

import csv
import math
import sqlite3
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from database.database import (
    DESTINATION_COLUMNS,
    IMAGE_COLUMNS,
    REQUIRED_DESTINATION_COLUMNS,
    SCHEMA_VERSION,
    DatasetValidationError,
    database_summary,
    get_connection,
    get_destination,
    initialize_database,
    load_destinations,
)
from database.journeys import (
    delete_journey,
    get_current_journey,
    get_journey,
    list_journeys,
    save_journey,
    set_current_journey,
)


class SavedJourneyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "journeys.db"
        self.owner, self.other = uuid4().hex, uuid4().hex
        destination = load_destinations()[0]
        self.journey = {
            "destination": destination,
            "recommendation": {"destination": destination["name"], "match_score": 82},
            "itinerary": {
                "destination": destination["name"],
                "duration": 3,
                "days": [],
            },
            "budget": {"destination": destination["name"], "total": 18000},
        }
        self.preferences = {"budget": 20000, "duration": 3, "interests": ["Culture"]}

    def save(self, owner=None, **kwargs):
        return save_journey(
            owner or self.owner,
            self.journey,
            self.preferences,
            db_path=self.db,
            **kwargs,
        )

    def test_save_initializes_database_and_preserves_snapshot(self):
        saved = self.save()
        self.assertEqual(saved["journey"], self.journey)
        self.assertEqual(saved["preferences"], self.preferences)
        self.assertNotIn("owner_id", saved)
        self.assertTrue(saved["is_current"])
        self.assertEqual(get_current_journey(self.owner, self.db), saved)
        self.assertEqual(get_journey(self.owner, saved["journey_id"], self.db), saved)
        self.journey["budget"]["total"] = 1
        self.preferences["interests"].append("Nature")
        reloaded = get_journey(self.owner, saved["journey_id"], self.db)
        self.assertEqual(reloaded["journey"]["budget"]["total"], 18000)
        self.assertEqual(reloaded["preferences"]["interests"], ["Culture"])

    def test_update_keeps_identity_and_creation_timestamp(self):
        first = self.save()
        self.journey["budget"]["total"] = 15000
        updated = self.save(journey_id=first["journey_id"])
        self.assertEqual(updated["journey_id"], first["journey_id"])
        self.assertEqual(updated["created_at"], first["created_at"])
        self.assertEqual(updated["journey"]["budget"]["total"], 15000)
        self.assertEqual(len(list_journeys(self.owner, self.db)), 1)

    def test_reads_and_mutations_cannot_cross_owners(self):
        first = self.save()
        other = self.save(self.other)
        identifier = first["journey_id"]
        self.assertIsNone(get_journey(self.other, identifier, self.db))
        self.assertFalse(delete_journey(self.other, identifier, self.db))
        with self.assertRaises(KeyError):
            self.save(self.other, journey_id=identifier)
        with self.assertRaises(KeyError):
            set_current_journey(self.other, identifier, self.db)
        self.assertEqual(get_current_journey(self.other, self.db), other)
        self.assertEqual(get_current_journey(self.owner, self.db), first)

    def test_at_most_one_current_journey_per_owner(self):
        first = self.save()
        second = self.save()
        third = self.save(make_current=False)
        other = self.save(self.other)
        self.assertEqual(
            get_current_journey(self.owner, self.db)["journey_id"], second["journey_id"]
        )
        selected = set_current_journey(self.owner, first["journey_id"], self.db)
        self.assertTrue(selected["is_current"])
        rows = list_journeys(self.owner, self.db)
        self.assertEqual(rows[0]["journey_id"], first["journey_id"])
        self.assertEqual(sum(row["is_current"] for row in rows), 1)
        self.assertFalse(
            get_journey(self.owner, third["journey_id"], self.db)["is_current"]
        )
        self.assertEqual(get_current_journey(self.other, self.db), other)

    def test_deleting_current_trip_does_not_delete_catalog(self):
        saved = self.save()
        self.assertTrue(delete_journey(self.owner, saved["journey_id"], self.db))
        self.assertFalse(delete_journey(self.owner, saved["journey_id"], self.db))
        self.assertIsNone(get_current_journey(self.owner, self.db))
        self.assertEqual(list_journeys(self.owner, self.db), [])
        self.assertIsNotNone(get_destination(saved["destination_id"], self.db))

    def test_invalid_snapshots_do_not_change_current_trip(self):
        first = self.save()
        for mutation in (
            lambda row: row["budget"].update(total=math.nan),
            lambda row: row["destination"].update(destination_id=99999),
            lambda row: row["recommendation"].update(destination="Wrong place"),
            lambda row: row["itinerary"].update(duration=True),
            lambda row: row.update(itinerary=[]),
        ):
            broken = deepcopy(self.journey)
            mutation(broken)
            with self.subTest(snapshot=broken), self.assertRaises(ValueError):
                save_journey(self.owner, broken, self.preferences, db_path=self.db)
        self.assertEqual(get_current_journey(self.owner, self.db), first)

    def test_owner_and_journey_identifiers_are_validated(self):
        for owner in ("", "traveler", "' OR 1=1 --", "0" * 32, None):
            with self.subTest(owner=owner), self.assertRaises(ValueError):
                list_journeys(owner, self.db)
        first = self.save()
        self.assertEqual(get_journey(str(uuid4()), first["journey_id"], self.db), None)
        with self.assertRaises(ValueError):
            get_journey(self.owner, "' OR 1=1 --", self.db)

    def test_database_rejects_bad_json_and_two_current_trips(self):
        first = self.save()
        second = self.save(make_current=False)
        with get_connection(self.db) as connection:
            for statement, parameters in (
                (
                    "UPDATE Saved_journeys SET journey_json = ? WHERE journey_id = ?",
                    ("not-json", first["journey_id"]),
                ),
                (
                    "UPDATE Saved_journeys SET preferences_json = ? WHERE journey_id = ?",
                    ("[]", first["journey_id"]),
                ),
                (
                    "UPDATE Saved_journeys SET is_current = 1 WHERE journey_id = ?",
                    (second["journey_id"],),
                ),
            ):
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(statement, parameters)


class MigrationAndImageMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "old.db"

    def create_old_database(self):
        initialize_database(self.db)
        with get_connection(self.db) as connection:
            connection.execute("DROP TABLE Saved_journeys")
            for column in IMAGE_COLUMNS:
                connection.execute(f"ALTER TABLE Destinations DROP COLUMN {column}")
            connection.execute(
                "INSERT INTO Users (user_id, display_name) VALUES ('existing', 'Existing traveler')"
            )
            connection.execute("PRAGMA user_version = 1")

    def test_migration_preserves_existing_data_and_is_repeatable(self):
        self.create_old_database()
        before = get_destination(1, self.db)
        initialize_database(self.db)
        initialize_database(self.db)
        after = get_destination(1, self.db)
        # Importing newly available photo metadata legitimately updates updated_at.
        stable = {key: value for key, value in before.items() if key != "updated_at"}
        self.assertEqual({key: after[key] for key in stable}, stable)
        initialize_database(self.db)
        self.assertEqual(get_destination(1, self.db), after)
        self.assertTrue(all(column in after for column in IMAGE_COLUMNS))
        summary = database_summary(self.db)
        self.assertEqual(summary["schema_version"], SCHEMA_VERSION)
        self.assertEqual(summary["tables"]["Users"], 1)
        self.assertEqual(summary["tables"]["Saved_journeys"], 0)
        self.assertEqual(summary["integrity_check"], ["ok"])

    def test_failed_migration_rolls_back_schema_and_version(self):
        self.create_old_database()
        with patch(
            "database.database._upsert_destinations",
            side_effect=sqlite3.IntegrityError("failure"),
        ):
            with self.assertRaises(sqlite3.IntegrityError):
                initialize_database(self.db)
        with get_connection(self.db) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM Users").fetchone()[0], 1
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(Destinations)")
            }
            self.assertFalse(set(IMAGE_COLUMNS) & columns)

    def write_catalog(self, row, columns):
        path = Path(self.temp.name) / "destinations.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_original_csv_still_loads_with_empty_image_metadata(self):
        path = self.write_catalog(load_destinations()[0], REQUIRED_DESTINATION_COLUMNS)
        row = load_destinations(path)[0]
        self.assertEqual(set(row), set(DESTINATION_COLUMNS))
        self.assertTrue(all(row[column] == "" for column in IMAGE_COLUMNS))

    def test_image_metadata_round_trips_to_database(self):
        row = dict(
            load_destinations()[0],
            image_path="assets/images/kathmandu.jpg",
            image_source="Wikimedia Commons",
            image_source_url="https://commons.wikimedia.org/wiki/File:Kathmandu.jpg",
            image_attribution="Example credited photographer",
            image_license="CC BY-SA 4.0",
            image_license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        )
        path = self.write_catalog(row, DESTINATION_COLUMNS)
        initialize_database(self.db, path)
        stored = get_destination(row["destination_id"], self.db)
        for column in IMAGE_COLUMNS:
            self.assertEqual(stored[column], row[column])

    def test_unsafe_local_paths_and_attribution_urls_are_rejected(self):
        for field, value in (
            ("image_path", "../secret.jpg"),
            ("image_path", "assets/images/../../secret.jpg"),
            ("image_path", "C:/secret.jpg"),
            ("image_path", "assets/images/script.html"),
            ("image_source_url", "javascript:alert(1)"),
            ("image_license_url", "https://name:secret@example.com/license"),
        ):
            row = dict(load_destinations()[0], **{field: value})
            with self.subTest(field=field, value=value), self.assertRaises(
                DatasetValidationError
            ):
                load_destinations(self.write_catalog(row, DESTINATION_COLUMNS))


if __name__ == "__main__":
    unittest.main()
