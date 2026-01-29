from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=120) as r, out_path.open("wb") as f:
        f.write(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="nymeria_download_urls.json", help="Path to download-urls JSON")
    ap.add_argument("--out", default="data/raw", help="Output directory for raw downloads")
    ap.add_argument(
        "--asset-key",
        default="narration_activity_summarization_csv",
        help="Which asset to download for each sequence (key in the JSON).",
    )
    ap.add_argument(
        "--max-seqs",
        type=int,
        default=3,
        help="Download at most N sequences. Use 0 for no limit (all).",
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="Download all sequences (overrides --max-seqs).",
    )
    args = ap.parse_args()

    cfg = json.loads(Path(args.json).read_text(encoding="utf-8"))
    sequences: dict = cfg["sequences"]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve limit logic
    unlimited = args.all or (args.max_seqs == 0)
    limit = None if unlimited else max(args.max_seqs, 0)

    n = 0
    skipped_missing = 0

    for seq_id, assets in sequences.items():
        if args.asset_key not in assets:
            skipped_missing += 1
            continue

        a = assets[args.asset_key]
        url = a["download_url"]
        fname = a["filename"]
        expected_sha1 = a["sha1sum"]

        out_path = out_dir / seq_id / fname

        if not out_path.exists():
            print(f"[download] {seq_id} -> {fname}")
            download(url, out_path)
        else:
            print(f"[skip] exists: {out_path}")

        got = sha1_file(out_path)
        if got != expected_sha1:
            raise RuntimeError(
                f"SHA1 mismatch for {out_path.name}: got {got}, expected {expected_sha1}"
            )

        n += 1
        if limit is not None and n >= limit:
            break

    if n == 0:
        raise RuntimeError(f"No {args.asset_key} assets found in JSON.")

    print(f"Extract done. Verified {n} file(s).")
    if skipped_missing:
        print(f"Note: {skipped_missing} sequence(s) did not contain asset_key='{args.asset_key}'.")


if __name__ == "__main__":
    main()
