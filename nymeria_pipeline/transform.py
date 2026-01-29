from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = {
    "request_id",
    "gaia_id",
    "start_time",
    "end_time",
    "annotator",
    "creation_time",
    "Describe my activity",
}

import csv

def read_activity_file(path: Path) -> pd.DataFrame:
    # Try comma-separated first (most common)
    df = pd.read_csv(path)
    if set(df.columns) == EXPECTED_COLUMNS:
        return df

    # Try tab-separated
    df = pd.read_csv(path, sep="\t")
    if set(df.columns) == EXPECTED_COLUMNS:
        return df

    # Last resort: sniff delimiter from first line
    sample = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
    dialect = csv.Sniffer().sniff(sample, delimiters=[",", "\t", ";", "|"])
    df = pd.read_csv(path, sep=dialect.delimiter)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument(
    "--strict",
    action="store_true",
    help="Fail on QC issues (default: clean and continue).",
)

    args = ap.parse_args()

    raw_dir = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []

    for seq_dir in sorted(raw_dir.iterdir()):
        if not seq_dir.is_dir():
            continue

        for csv_path in seq_dir.glob("*_narration_activity_summarization.csv"):
            # Your file is tab-separated
            df = read_activity_file(csv_path)

            if set(df.columns) != EXPECTED_COLUMNS:
             raise ValueError(
                f"Schema mismatch in {csv_path}\n"
                f"Expected: {sorted(EXPECTED_COLUMNS)}\n"
                f"Got: {sorted(set(df.columns))}\n"
                f"Tip: file may have an unexpected delimiter/quoting."
            )

            df = df.rename(columns={
                "Describe my activity": "narration_text",
                "annotator": "annotator_id",
            })

            df["sequence_id"] = seq_dir.name
            df["start_time_sec"] = df["start_time"].astype(float)
            df["end_time_sec"] = df["end_time"].astype(float)
            df["duration_sec"] = df["end_time_sec"] - df["start_time_sec"]

            df["narration_text"] = df["narration_text"].astype(str).str.strip()
            df["narration_len"] = df["narration_text"].str.len()

            # Per-sequence overlap checks
            df = df.sort_values("start_time_sec").reset_index(drop=True)
            df["overlaps_next"] = df["end_time_sec"] > df["start_time_sec"].shift(-1)

            dfs.append(df[[
                "sequence_id",
                "gaia_id",
                "request_id",
                "annotator_id",
                "creation_time",
                "start_time_sec",
                "end_time_sec",
                "duration_sec",
                "narration_text",
                "narration_len",
                "overlaps_next",
            ]])

    if not dfs:
        raise RuntimeError("No *_narration_activity_summarization.csv found under data/raw/<sequence_id>/")

    out_df = pd.concat(dfs, ignore_index=True)

    # Global sanity checks
    bad_mask = df["duration_sec"] <= 0
    num_bad = int(bad_mask.sum())

    if num_bad > 0:
        bad_examples = df.loc[bad_mask, [
            "sequence_id", "gaia_id", "start_time_sec", "end_time_sec", "duration_sec",
            "narration_text"
        ]].head(10)

        msg = (
            f"Found {num_bad} row(s) with non-positive durations (end_time <= start_time).\n"
            f"Examples:\n{bad_examples.to_string(index=False)}\n"
        )

        if args.strict:
            raise RuntimeError(msg)

        # non-strict: drop and continue
        print("[warn]", msg)
        df = df.loc[~bad_mask].copy()

    qc_dir = Path(args.out) / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    if num_bad > 0 and not args.strict:
        bad_examples.to_csv(qc_dir / "non_positive_durations_examples.csv", index=False)

    if out_df["narration_len"].eq(0).mean() > 0.05:
        raise RuntimeError("Too many empty narrations (>5%).")

    parquet_path = out_dir / "nymeria_narration_activity.parquet"
    out_df.to_parquet(parquet_path, index=False)

    stats = {
        "rows": int(len(out_df)),
        "sequences": int(out_df["sequence_id"].nunique()),
        "participants": int(out_df["gaia_id"].nunique()),
        "avg_duration_sec": float(round(out_df["duration_sec"].mean(), 3)),
        "avg_narration_len": float(round(out_df["narration_len"].mean(), 2)),
        "overlap_rate": float(round(out_df["overlaps_next"].fillna(False).mean(), 4)),
    }
    (out_dir / "stats.json").write_text(pd.Series(stats).to_json(indent=2), encoding="utf-8")

    print(f"Transform done -> {parquet_path}")
    print(stats)


if __name__ == "__main__":
    main()
