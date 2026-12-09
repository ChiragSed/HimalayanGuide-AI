"""Image maintenance regression tests use controlled provider responses, no network."""

from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import httpx
from PIL import Image

from src.images.image_fetcher import (
    ImageFetchError,
    PhotoCandidate,
    WikimediaPhotoFetcher,
    location_relevance,
    parse_candidate,
    search_queries,
    usable_license,
)
from src.images.image_manager import (
    DestinationImageManager,
    resolve_image_path,
    slugify,
)


def image_bytes(color="green", size=(1600, 900)):
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def candidate(name="Pokhara", color="green"):
    return PhotoCandidate(
        name,
        f"https://upload.wikimedia.org/{name}.jpg",
        f"https://commons.wikimedia.org/wiki/File:{name}.jpg",
        "Real creator",
        "CC BY-SA 4.0",
        "https://creativecommons.org/licenses/by-sa/4.0/",
        1600,
        900,
        f"{name} in Nepal",
        color,
        110,
    )


class CandidateTests(unittest.TestCase):
    def test_permissive_license_metadata_required(self):
        self.assertTrue(
            usable_license(
                "CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/"
            )
        )
        self.assertTrue(
            usable_license(
                "Public domain", "https://creativecommons.org/publicdomain/mark/1.0/"
            )
        )
        self.assertFalse(usable_license("CC BY-SA 4.0", ""))
        self.assertFalse(
            usable_license(
                "CC BY-NC 4.0", "https://creativecommons.org/licenses/by-nc/4.0/"
            )
        )
        self.assertFalse(
            usable_license(
                "CC BY 4.0", "https://creativecommons.org.attacker.com/licenses/by/4.0/"
            )
        )

    def test_location_requires_distinctive_name(self):
        self.assertGreater(
            location_relevance("Pokhara Lakeside", "Pokhara lake Nepal"), 0.5
        )
        self.assertEqual(
            location_relevance("Everest Base Camp", "Annapurna Base Camp Nepal"), 0
        )
        self.assertEqual(location_relevance("Rara Lake", "Lake in Nepal"), 0)
        self.assertEqual(
            location_relevance("Patan Durbar Square", "Kathmandu Durbar Square"), 0
        )

    def test_safe_slug_and_alternative_queries(self):
        self.assertEqual(slugify("Everest Base Camp"), "everest_base_camp")
        self.assertEqual(slugify("../../Pokhara"), "pokhara")
        self.assertIn("Mardi Himal Nepal landscape", search_queries("Mardi Himal Trek"))

    def test_candidate_rejects_unclear_license_and_unrelated_locations(self):
        photo = candidate()
        info = {
            "mime": "image/jpeg",
            "width": 2000,
            "height": 1000,
            "url": photo.download_url,
            "descriptionurl": photo.source_url,
            "extmetadata": {
                "Artist": {"value": "<a>Real creator</a>"},
                "LicenseShortName": {"value": photo.license},
                "LicenseUrl": {"value": photo.license_url},
            },
        }
        page = {"title": "File:Pokhara lake view.jpg", "imageinfo": [info]}
        parsed = parse_candidate(page, "Pokhara Lakeside")
        self.assertEqual(parsed.artist, "Real creator")
        self.assertIsNone(parse_candidate(page, "Everest Base Camp"))
        info["extmetadata"]["LicenseUrl"]["value"] = ""
        self.assertIsNone(parse_candidate(page, "Pokhara Lakeside"))

    def test_network_failure_and_bounded_response(self):
        def fail(request):
            raise httpx.ConnectError("network unavailable", request=request)

        with httpx.Client(transport=httpx.MockTransport(fail)) as client:
            fetcher = WikimediaPhotoFetcher(client=client, retries=0)
            with self.assertRaisesRegex(ImageFetchError, "could not be reached"):
                fetcher.search("Pokhara Nepal", "Pokhara")
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, content=b"12345")
            )
        ) as client:
            fetcher = WikimediaPhotoFetcher(client=client, retries=0)
            with self.assertRaisesRegex(ImageFetchError, "download limit"):
                fetcher._get("https://upload.wikimedia.org/photo.jpg", maximum=4)


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "data").mkdir()
        (self.root / "assets" / "images").mkdir(parents=True)
        self.path = self.root / "data" / "destinations.csv"
        self.fields = [
            "destination_id",
            "name",
            "description",
            "latitude",
            "custom_field",
        ]
        self.rows = [
            {
                "destination_id": "1",
                "name": "Pokhara",
                "description": "A lake, and mountains",
                "latitude": "28.2096",
                "custom_field": "keep me",
            }
        ]
        self.write_rows()
        self.fetcher = Mock()
        self.fetcher.search.return_value = [candidate()]
        self.fetcher.download.return_value = image_bytes()

    def write_rows(self):
        with self.path.open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(self.rows)

    def read_rows(self):
        with self.path.open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    def manager(self):
        return DestinationImageManager(root=self.root, fetcher=self.fetcher)

    def test_download_records_real_metadata_preserves_columns_and_reuses_on_rerun(self):
        report = self.manager().run()
        self.assertEqual(report["downloaded"], 1)
        row = self.read_rows()[0]
        for key in self.fields:
            self.assertEqual(row[key], self.rows[0][key])
        self.assertEqual(row["image_attribution"], "Real creator")
        self.assertEqual(row["image_path"], "assets/images/pokhara.jpg")
        before = self.path.read_bytes()
        self.fetcher.reset_mock()
        report = self.manager().run()
        self.assertEqual(report["already_available"], 1)
        self.fetcher.search.assert_not_called()
        self.assertEqual(before, self.path.read_bytes())

    def test_existing_bundled_credit_reused_without_network(self):
        assets = self.root / "assets" / "images"
        (assets / "lake.jpg").write_bytes(image_bytes())
        (assets / "credits.json").write_text(
            json.dumps(
                {
                    "lake": {
                        "file": "lake.jpg",
                        "alt": "Pokhara in Nepal",
                        "artist": "Existing creator",
                        "source": candidate().source_url,
                        "license": candidate().license,
                        "license_url": candidate().license_url,
                    }
                }
            )
        )
        report = self.manager().run()
        self.assertEqual(report["reused"], 1)
        self.fetcher.search.assert_not_called()
        self.assertEqual(self.read_rows()[0]["image_attribution"], "Existing creator")

    def test_failure_does_not_remove_destination_and_uses_shared_fallback(self):
        self.fetcher.search.side_effect = ImageFetchError("Network unavailable")
        fallback = self.root / "assets" / "images" / "annapurna.jpg"
        fallback.write_bytes(image_bytes())
        report = self.manager().run()
        self.assertEqual(report["failed"], 1)
        rows = self.read_rows()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["image_path"], "")
        self.assertEqual(resolve_image_path(rows[0], root=self.root), fallback)

    def test_corrupt_candidate_is_skipped_and_next_candidate_downloads(self):
        self.fetcher.search.return_value = [
            candidate("Pokhara broken"),
            candidate("Pokhara lake"),
        ]
        self.fetcher.download.side_effect = [b"not an image", image_bytes()]
        report = self.manager().run()
        self.assertEqual(report["downloaded"], 1)
        self.assertEqual(self.fetcher.download.call_count, 2)

    def test_alternative_search_and_new_destination_need_no_code_change(self):
        self.rows[0]["name"] = "New Mountain Village"
        self.write_rows()
        self.fetcher.search.side_effect = [[], [candidate("New Mountain Village")]]
        report = self.manager().run()
        self.assertEqual(report["downloaded"], 1)
        self.assertEqual(
            self.read_rows()[0]["image_path"], "assets/images/new_mountain_village.jpg"
        )

    def test_duplicate_bytes_are_not_attached_to_another_location(self):
        self.rows.append(dict(self.rows[0], destination_id="2", name="Patan"))
        self.write_rows()
        self.fetcher.search.side_effect = lambda query, name: [candidate(name)]
        report = self.manager().run()
        self.assertEqual(report["downloaded"], 1)
        self.assertEqual(report["failed"], 1)

    def test_reviewed_rejection_is_replaced_and_not_reused(self):
        self.manager().run()
        credits_path = self.root / "assets" / "images" / "credits.json"
        credits = json.loads(credits_path.read_text(encoding="utf-8"))
        credits["pokhara"]["review_status"] = "rejected"
        credits_path.write_text(json.dumps(credits), encoding="utf-8")
        self.fetcher.search.return_value = [candidate(), candidate("Pokhara view")]
        self.fetcher.download.return_value = image_bytes(color="blue")
        report = self.manager().run()
        self.assertEqual(report["already_available"], 0)
        self.assertEqual(report["downloaded"], 1)
        self.assertIn("Pokhara view", self.read_rows()[0]["image_source_url"])

    def test_resize_limits_and_jpeg_output(self):
        self.fetcher.download.return_value = image_bytes(size=(3500, 2200))
        self.manager().run()
        with Image.open(self.root / "assets" / "images" / "pokhara.jpg") as photo:
            self.assertEqual(photo.format, "JPEG")
            self.assertLessEqual(photo.width, 1800)
            self.assertLessEqual(photo.height, 1400)

    def test_missing_metadata_retriggers_download_and_path_cannot_escape(self):
        self.fields.append("image_path")
        self.rows[0]["image_path"] = "../../outside.jpg"
        self.write_rows()
        self.assertIsNone(resolve_image_path(self.rows[0], root=self.root))
        report = self.manager().run()
        self.assertEqual(report["downloaded"], 1)

    def test_concurrent_csv_change_is_preserved(self):
        def update_and_search(query, name):
            self.path.write_text("changed by another writer", encoding="utf-8")
            return [candidate()]

        self.fetcher.search.side_effect = update_and_search
        with self.assertRaisesRegex(RuntimeError, "changed during download"):
            self.manager().run()
        self.assertEqual(self.path.read_text(), "changed by another writer")

    def test_invalid_csv_never_overwritten(self):
        self.path.write_text("wrong,fields\n1,2\n", encoding="utf-8")
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "CSV needs"):
            self.manager().run()
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
