"""Run manually after adding destinations; the Streamlit app only reads local images."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.images.image_manager import DestinationImageManager  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--destination",
        action="append",
        help="Exact name; repeat to process several destinations.",
    )
    parser.add_argument(
        "--limit", type=int, help="Maximum destinations needing images to attempt."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Attach already bundled, licensed photos without networking.",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        report = DestinationImageManager().run(
            names=args.destination,
            limit=args.limit,
            offline=args.offline,
            progress=lambda name, status: print(f"{name}: {status}", flush=True),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Image acquisition could not finish: {exc}", file=sys.stderr)
        return 1
    print("\nIMAGE FETCHING REPORT")
    for label, key in [
        ("Total destinations", "total"),
        ("Images already available", "already_available"),
        ("Images downloaded", "downloaded"),
        ("Images reused", "reused"),
        ("Images failed", "failed"),
        ("Destinations skipped", "skipped"),
    ]:
        print(f"{label}: {report[key]}")
    if report["failures"]:
        print("\nFailed destinations (the shared Nepal landscape remains available):")
        for failure in report["failures"]:
            print(f"- {failure['destination']}: {failure['reason']}")
    return 0  # Partial failures are reported; one missing photo never aborts the batch.


if __name__ == "__main__":
    raise SystemExit(main())
