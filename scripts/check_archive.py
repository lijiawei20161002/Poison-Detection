#!/usr/bin/env python3
"""Verify original archive hashes; allow removal of identical active CSV copies."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "archive/manifest.json").read_text())
    legacy = ROOT / manifest["archive_root"]
    failures = []
    for name, digest in manifest["files"].items():
        path = legacy / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            failures.append(name)
    aggregates = ["docs/data_statistics.csv", *[
        "docs/aggregate_results/" + name for name in
        ["calibration_by_seed.csv", "detection_by_seed.csv", "removal_by_seed.csv"]]]
    for name in aggregates:
        if name not in manifest["files"]:
            failures.append("aggregate missing from archive manifest: " + name)
        path = ROOT / name
        archived = legacy / name
        if path.exists() and (not path.is_file() or not archived.is_file()
                              or path.read_bytes() != archived.read_bytes()):
            failures.append("active aggregate: " + name)
    if failures:
        raise SystemExit("Preservation check failed: " + ", ".join(failures))
    print(f"Verified {len(manifest['files'])} archived files, including {len(aggregates)} historical aggregate CSVs.")
    print("This checks preservation, not scientific validity or release readiness.")


if __name__ == "__main__":
    main()
