# file: scripts/make_splits.py

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from common import REQUIRED_REFERENCE_COLUMNS, read_csv, require_columns, write_csv  # noqa: E402


def make_splits(
    input_path: str,
    reference_output: str,
    holdout_output: str,
    holdout_frac: float = 0.3,
    random_seed: int = 42,
) -> None:
    df = read_csv(input_path)
    require_columns(df, REQUIRED_REFERENCE_COLUMNS, "labeled examples")

    # Stratify manually by mailability_label so each split has a class mix.
    holdout_parts = []
    reference_parts = []

    for _, group in df.groupby("mailability_label", dropna=False):
        shuffled = group.sample(frac=1.0, random_state=random_seed)
        n_holdout = max(1, round(len(shuffled) * holdout_frac)) if len(shuffled) > 1 else 0
        holdout_parts.append(shuffled.head(n_holdout))
        reference_parts.append(shuffled.iloc[n_holdout:])

    holdout_df = pd.concat(holdout_parts).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    reference_df = pd.concat(reference_parts).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    write_csv(reference_df, reference_output)
    write_csv(holdout_df, holdout_output)

    print(f"Wrote reference split: {reference_output} ({len(reference_df)} rows)")
    print(f"Wrote holdout split: {holdout_output} ({len(holdout_df)} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split labeled examples into RAG reference and holdout files.")
    parser.add_argument("--input", default="data/reference_examples.csv")
    parser.add_argument("--reference-output", default="data/reference_index_examples.csv")
    parser.add_argument("--holdout-output", default="data/holdout_examples.csv")
    parser.add_argument("--holdout-frac", type=float, default=0.3)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_splits(
        input_path=args.input,
        reference_output=args.reference_output,
        holdout_output=args.holdout_output,
        holdout_frac=args.holdout_frac,
        random_seed=args.random_seed,
    )
