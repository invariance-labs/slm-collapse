"""
Convenience loader for the SLM-Collapse results dataset.

The full results file (39,200 rows: 14 models x 2,800 items) ships gzipped
in results/20b_all_raw_results.csv.gz to keep the repo lightweight. This
module gives you a one-line way to load it as a pandas DataFrame without
worrying about the compression.

Usage:
    from scripts.load_results import load_results
    df = load_results()
    print(df.head())

Or from the command line, to decompress a plain .csv copy to disk:
    python3 scripts/load_results.py --extract
"""

from __future__ import annotations

import argparse
import gzip
import os
import shutil

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GZ_PATH = os.path.join(REPO_ROOT, "results", "20b_all_raw_results.csv.gz")
CSV_PATH = os.path.join(REPO_ROOT, "results", "20b_all_raw_results.csv")


def load_results(as_bool: bool = True) -> pd.DataFrame:
    """Load the full results dataset directly from the gzipped file.

    Parameters
    ----------
    as_bool : bool
        If True (default), casts the `is_correct` column to a proper
        Python bool (pandas sometimes reads it as an object/string
        column depending on version). Set False to skip this.
    """
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
    elif os.path.exists(GZ_PATH):
        df = pd.read_csv(GZ_PATH, compression="gzip")
    else:
        raise FileNotFoundError(
            f"Could not find results at {CSV_PATH} or {GZ_PATH}. "
            "Did you clone the repo with the results/ directory intact?"
        )
    if as_bool and "is_correct" in df.columns:
        df["is_correct"] = df["is_correct"].astype(bool)
    return df


def extract_csv() -> str:
    """Decompress the gzipped results to a plain .csv file on disk, for
    tools that can't read gzip directly (e.g. spreadsheet software)."""
    if not os.path.exists(GZ_PATH):
        raise FileNotFoundError(f"Compressed results not found at {GZ_PATH}")
    with gzip.open(GZ_PATH, "rb") as f_in, open(CSV_PATH, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    return CSV_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load or extract the SLM-Collapse results dataset")
    parser.add_argument("--extract", action="store_true", help="Decompress to a plain .csv file on disk")
    args = parser.parse_args()

    if args.extract:
        path = extract_csv()
        print(f"Extracted to {path}")
    else:
        df = load_results()
        print(f"Loaded {len(df)} rows, {df['model'].nunique()} models, "
              f"{df['task_family'].nunique()} task families.")
        print(df.head())
