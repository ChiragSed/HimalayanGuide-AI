"""Phase 1 integrity tests; run with python -m unittest discover -s tests -v."""

from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from database.database import (
    CATEGORIES,
    DESTINATION_COLUMNS,
    REGIONS,
    TABLES,
    DatasetValidationError,
    database_summary,
    get_connection,
    get_destination,
    import_destinations,
    initialize_database,
    list_destinations,
    load_destinations,
)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.csv_path = Path(self.temporary.name) / "destinations.csv"
        self.rows = load_destinations()

    def write_csv(self, rows, fields=DESTINATION_COLUMNS):
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return self.csv_path

    def test_catalog_coverage_and_stable_ids(self):
        self.assertGreaterEqual(len(self.rows), 50)
        self.assertEqual({row["category"] for row in self.rows}, CATEGORIES)
        self.assertEqual({row["region"] for row in self.rows}, REGIONS)
        self.assertEqual(
            len({row["destination_id"] for row in self.rows}), len(self.rows)
        )
        self.assertEqual(self.rows[0]["name"], "Kathmandu Durbar Square")

    def test_bom_unicode_and_season_normalization(self):
        row = dict(self.rows[0], name="काठमाडौँ", best_season="winter; spring;autumn")
        loaded = load_destinations(self.write_csv([row]))
        self.assertEqual(loaded[0]["name"], "काठमाडौँ")
        self.assertEqual(loaded[0]["best_season"], "spring;autumn;winter")

    def test_duplicate_ids_and_case_insensitive_names_are_rejected(self):
        for duplicate in (
            dict(self.rows[1], destination_id=self.rows[0]["destination_id"]),
            dict(self.rows[1], name=self.rows[0]["name"].upper()),
        ):
            with self.subTest(duplicate=duplicate["name"]):
                with self.assertRaisesRegex(
                    DatasetValidationError, "line 3: duplicate"
                ):
                    load_destinations(self.write_csv([self.rows[0], duplicate]))

    def test_invalid_field_values_are_rejected_with_line_number(self):
        bad_values = {
            "destination_id": [0, -1, "1.5"],
            "name": ["", "   "],
            "category": ["Beach"],
            "region": ["Unknown"],
            "difficulty": ["extreme"],
            "cost_level": ["cheap"],
            "latitude": ["nan", "inf", 90],
            "longitude": ["-inf", 0],
            "recommended_days": [0, 91, "1.5"],
            "activities": ["hiking;;boating", "hiking;hiking", "Hiking"],
            "best_season": ["monsoon", "spring;spring", "spring;"],
            "image_url": [
                "javascript:alert(1)",
                "http://example.com/a.jpg",
                "https://",
                "https://user:secret@example.com/a.jpg",
            ],
        }
        for field, values in bad_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(DatasetValidationError, "line 2:"):
                        load_destinations(
                            self.write_csv([dict(self.rows[0], **{field: value})])
                        )

    def test_empty_and_malformed_csv_are_rejected(self):
        with self.assertRaisesRegex(DatasetValidationError, "at least one"):
            load_destinations(self.write_csv([]))
        for body in (
            "",
            "destination_id,name\n1,Example\n",
            ",".join(DESTINATION_COLUMNS) + "\n1,Example\n",
        ):
            with self.subTest(body=body):
                self.csv_path.write_text(body, encoding="utf-8")
                with self.assertRaises(DatasetValidationError):
                    load_destinations(self.csv_path)

    def test_extra_columns_in_a_row_are_rejected(self):
        path = self.write_csv([self.rows[0]])
        with path.open("a", encoding="utf-8") as target:
            target.write(",".join(["extra"] * 14) + "\n")
        with self.assertRaisesRegex(DatasetValidationError, "extra columns"):
            load_destinations(path)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.db_path = Path(self.temporary.name) / "nested" / "test.db"
        self.catalog = load_destinations()
        initialize_database(self.db_path)

    def write_csv(self, rows):
        path = Path(self.temporary.name) / "import.csv"
        with path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=DESTINATION_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def add_user_preferences(self):
        with get_connection(self.db_path) as connection:
            connection.execute(
                "INSERT INTO Users (user_id, display_name) VALUES (?, ?)",
                ("traveler-1", "Traveler's name"),
            )
            connection.execute(
                "INSERT INTO Preferences (preference_id, user_id, budget, trip_duration, travel_style, interests, "
                "fitness_level, travel_companion, preferred_season, preferred_destination, rating) "
                "VALUES (1, 'traveler-1', 30000, 5, 'active', 'Adventure;Nature', 'moderate', 'friends', 'autumn', 1, 4)"
            )

    def add_recommendation(self):
        self.add_user_preferences()
        with get_connection(self.db_path) as connection:
            connection.execute(
                "INSERT INTO Recommendations (user_id, preference_id, destination_id, match_score, rank, explanation, model_version) "
                "VALUES ('traveler-1', 1, 1, 0.8, 1, 'Test explanation', 'test-only')"
            )

    def test_seven_tables_and_integrity(self):
        summary = database_summary(self.db_path)
        self.assertEqual(set(summary["tables"]), set(TABLES))
        self.assertEqual(summary["tables"]["Destinations"], len(self.catalog))
        self.assertTrue(
            all(
                count == 0
                for table, count in summary["tables"].items()
                if table != "Destinations"
            )
        )
        self.assertEqual(summary["integrity_check"], ["ok"])
        self.assertEqual(summary["foreign_key_violations"], [])
        with get_connection(self.db_path) as connection:
            actual = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertEqual(actual, set(TABLES))

    def test_repeat_initialization_preserves_rows_timestamps_and_references(self):
        self.add_recommendation()
        before = get_destination(1, self.db_path)
        initialize_database(self.db_path)
        initialize_database(self.db_path)
        self.assertEqual(before, get_destination(1, self.db_path))
        summary = database_summary(self.db_path)
        self.assertEqual(summary["tables"]["Destinations"], len(self.catalog))
        self.assertEqual(summary["tables"]["Recommendations"], 1)
        self.assertEqual(summary["tables"]["Users"], 1)

    def test_import_updates_in_place_and_keeps_unlisted_destinations(self):
        self.add_recommendation()
        row = dict(self.catalog[0], description="Updated editorial description.")
        self.assertEqual(import_destinations(self.write_csv([row]), self.db_path), 1)
        self.assertEqual(
            get_destination(1, self.db_path)["description"], row["description"]
        )
        summary = database_summary(self.db_path)
        self.assertEqual(summary["tables"]["Destinations"], len(self.catalog))
        self.assertEqual(summary["tables"]["Recommendations"], 1)

    def test_invalid_csv_makes_no_changes(self):
        before = list_destinations(self.db_path)
        rows = [
            dict(self.catalog[0], description="Must not persist"),
            dict(self.catalog[1], latitude="NaN"),
        ]
        with self.assertRaises(DatasetValidationError):
            import_destinations(self.write_csv(rows), self.db_path)
        self.assertEqual(list_destinations(self.db_path), before)

    def test_database_conflict_rolls_back_entire_import(self):
        before = get_destination(1, self.db_path)
        rows = [
            dict(self.catalog[0], description="Must be rolled back"),
            dict(self.catalog[1], destination_id=999),
        ]
        with self.assertRaises(sqlite3.IntegrityError):
            import_destinations(self.write_csv(rows), self.db_path)
        self.assertEqual(get_destination(1, self.db_path), before)
        self.assertIsNone(get_destination(999, self.db_path))

    def test_schema_and_seed_share_a_transaction(self):
        path = Path(self.temporary.name) / "rollback.db"

        def fail_import(connection, records):
            connection.execute("INSERT INTO Users (user_id) VALUES ('must-rollback')")
            raise sqlite3.IntegrityError("simulated write failure")

        with patch("database.database._upsert_destinations", side_effect=fail_import):
            with self.assertRaises(sqlite3.IntegrityError):
                initialize_database(path)
        with get_connection(path) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], 0)
            self.assertEqual(
                connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall(),
                [],
            )

    def test_schema_only_and_then_seed(self):
        path = Path(self.temporary.name) / "empty.db"
        self.assertEqual(initialize_database(path, csv_path=None), 0)
        self.assertEqual(database_summary(path)["tables"]["Destinations"], 0)
        initialize_database(path)
        self.assertEqual(
            database_summary(path)["tables"]["Destinations"], len(self.catalog)
        )

    def test_foreign_keys_enabled_for_each_connection(self):
        for _ in range(2):
            with get_connection(self.db_path) as connection:
                self.assertEqual(
                    connection.execute("PRAGMA foreign_keys").fetchone()[0], 1
                )
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "INSERT INTO Chat_history (user_id, session_id, role, content) VALUES ('missing', 's', 'user', 'Hi')"
                    )

    def test_recommendation_cannot_reference_another_users_preferences(self):
        self.add_user_preferences()
        with get_connection(self.db_path) as connection:
            connection.execute("INSERT INTO Users (user_id) VALUES ('traveler-2')")
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO Recommendations (user_id, preference_id, destination_id, match_score, rank, explanation, model_version) "
                    "VALUES ('traveler-2', 1, 1, 0.8, 1, 'Wrong user', 'test-only')"
                )

    def test_user_deletion_cascades_without_deleting_destinations(self):
        self.add_recommendation()
        with get_connection(self.db_path) as connection:
            connection.execute(
                "INSERT INTO Chat_history (user_id, session_id, role, content) VALUES ('traveler-1', 's', 'user', 'Hi')"
            )
            connection.execute("DELETE FROM Users WHERE user_id = 'traveler-1'")
        counts = database_summary(self.db_path)["tables"]
        for table in ("Users", "Preferences", "Recommendations", "Chat_history"):
            self.assertEqual(counts[table], 0)
        self.assertEqual(counts["Destinations"], len(self.catalog))

    def test_database_checks_reject_invalid_values(self):
        with get_connection(self.db_path) as connection:
            for sql in (
                "UPDATE Destinations SET latitude = 99 WHERE destination_id = 1",
                "UPDATE Destinations SET recommended_days = 1.5 WHERE destination_id = 1",
                "UPDATE Destinations SET best_season = 'springsummer' WHERE destination_id = 1",
                "UPDATE Destinations SET category = 'Beach' WHERE destination_id = 1",
                "INSERT INTO Routes (origin_destination_id, destination_id, transport_mode, distance_km, duration_hours, source) VALUES (1, 1, 'road', 2, 1, 'test')",
                "INSERT INTO Weather (destination_id, temperature_c, condition, rain_probability, travel_suitability, source, observed_at, fetched_at, expires_at) VALUES (1, 22, 'Clear', 101, 'good', 'test', '2026-09-29T00:00:00Z', '2026-09-29T00:00:00Z', '2026-09-29T01:00:00Z')",
            ):
                with self.subTest(sql=sql):
                    with self.assertRaises(sqlite3.IntegrityError):
                        connection.execute(sql)

    def test_weather_and_routes_accept_valid_rows_and_reject_invalid_cache_expiry(self):
        with get_connection(self.db_path) as connection:
            connection.execute(
                "INSERT INTO Routes (origin_destination_id, destination_id, transport_mode, distance_km, duration_hours, source, geometry_json) "
                "VALUES (1, 2, 'road', 7.5, 0.5, 'test-only', NULL)"
            )
            connection.execute(
                "INSERT INTO Weather (destination_id, temperature_c, condition, rain_probability, travel_suitability, source, observed_at, fetched_at, expires_at) "
                "VALUES (1, 22, 'Clear', NULL, 'unknown', 'test-only', '2026-09-29T00:00:00Z', '2026-09-29T00:00:00Z', '2026-09-29T01:00:00Z')"
            )
            for sql in (
                "UPDATE Weather SET expires_at = '2026-09-28T00:00:00Z'",
                "UPDATE Weather SET fetched_at = 'invalid'",
                "UPDATE Routes SET geometry_json = 'not-json'",
            ):
                with self.subTest(sql=sql):
                    with self.assertRaises(sqlite3.IntegrityError):
                        connection.execute(sql)

    def test_filters_and_literal_search(self):
        rows = list_destinations(
            self.db_path,
            category="Culture",
            region="Bagmati",
            max_days=1,
            season="winter",
            cost_level="low",
        )
        self.assertGreater(len(rows), 0)
        self.assertTrue(
            all(
                row["category"] == "Culture"
                and row["region"] == "Bagmati"
                and row["recommended_days"] <= 1
                for row in rows
            )
        )
        self.assertEqual(
            list_destinations(self.db_path, search="patan")[0]["destination_id"], 2
        )
        self.assertEqual(list_destinations(self.db_path, search="%' OR 1=1 --"), [])
        self.assertEqual(list_destinations(self.db_path, search="%"), [])
        self.assertIsNone(get_destination(999, self.db_path))
        with self.assertRaises(ValueError):
            list_destinations(self.db_path, max_days=True)
        with self.assertRaises(ValueError):
            list_destinations(self.db_path, season="monsoon")

    def test_connection_rolls_back_and_closes_on_failure(self):
        with self.assertRaises(RuntimeError):
            with get_connection(self.db_path) as connection:
                connection.execute(
                    "INSERT INTO Users (user_id) VALUES ('rollback-user')"
                )
                raise RuntimeError("test rollback")
        self.assertEqual(database_summary(self.db_path)["tables"]["Users"], 0)
        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_unrecognized_database_versions_are_not_modified(self):
        with get_connection(self.db_path) as connection:
            connection.execute("PRAGMA user_version = 999")
        with self.assertRaisesRegex(RuntimeError, "Unsupported schema version"):
            initialize_database(self.db_path)
        path = Path(self.temporary.name) / "unversioned.db"
        with get_connection(path) as connection:
            connection.execute("CREATE TABLE existing_data (id INTEGER)")
        with self.assertRaisesRegex(RuntimeError, "unversioned database"):
            initialize_database(path)


if __name__ == "__main__":
    unittest.main()
