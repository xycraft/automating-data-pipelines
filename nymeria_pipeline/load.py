from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    args = ap.parse_args()

    pdir = Path(args.processed)
    parquet_path = pdir / "nymeria_narration_activity.parquet"
    stats_path = pdir / "stats.json"

    if not parquet_path.exists():
        raise RuntimeError(f"Missing {parquet_path}. Run transform first.")

    manifest = {
        "artifacts": [
            {
                "name": "nymeria_narration_activity.parquet",
                "path": str(parquet_path),
                "bytes": parquet_path.stat().st_size,
                "sha1": sha1_file(parquet_path),
            }
        ]
    }

    if stats_path.exists():
        manifest["artifacts"].append({
            "name": "stats.json",
            "path": str(stats_path),
            "bytes": stats_path.stat().st_size,
            "sha1": sha1_file(stats_path),
        })

    (pdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Load done ->", pdir / "manifest.json")


if __name__ == "__main__":
    main()
