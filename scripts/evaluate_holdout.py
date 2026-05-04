# file: scripts/evaluate_holdout.py

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

sys.path.append(str(Path(__file__).resolve().parent))
from common import read_csv, write_csv  # noqa: E402
from classify_with_rag import classify_file  # noqa: E402


def evaluate(
    config: str,
    reference_path: str,
    holdout_path: str,
    predictions_output: str,
    report_output: str,
    limit: int | None = None,
) -> None:
    holdout_df = read_csv(holdout_path)

    # classify_file expects incoming-style ID. Preserve example_id but add row_id if absent.
    if "row_id" not in holdout_df.columns:
        holdout_df = holdout_df.copy()
        holdout_df["row_id"] = holdout_df.get("example_id", pd.Series(range(1, len(holdout_df) + 1))).astype(str)
        temp_holdout_path = "data/_tmp_holdout_incoming.csv"
        write_csv(holdout_df, temp_holdout_path)
    else:
        temp_holdout_path = holdout_path

    pred_df = classify_file(
        config_path=config,
        reference_path=reference_path,
        incoming_path=temp_holdout_path,
        output_path=predictions_output,
        limit=limit,
    )

    if "mailability_label" not in pred_df.columns:
        raise ValueError("Holdout data must include mailability_label for evaluation.")

    y_true = pred_df["mailability_label"].astype(str)
    y_pred = pred_df["predicted_mailability_label"].astype(str)
    labels = ["valid_as_is", "fixable", "missing_too_much"]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)

    exact_clean_match = None
    if "cleaned_address_expected" in pred_df.columns:
        comparable = pred_df[pred_df["mailability_label"].isin(["valid_as_is", "fixable"])].copy()
        if len(comparable) > 0:
            exact_clean_match = (
                comparable["cleaned_address_expected"].fillna("").str.strip().str.lower()
                == comparable["cleaned_address"].fillna("").str.strip().str.lower()
            ).mean()

    lines = []
    lines.append("Confusion matrix rows=true, columns=predicted")
    lines.append("," + ",".join(labels))
    for label, row in zip(labels, cm):
        lines.append(label + "," + ",".join(map(str, row)))
    lines.append("")
    lines.append(report)
    if exact_clean_match is not None:
        lines.append(f"\nExact cleaned-address match among valid/fixable rows: {exact_clean_match:.3f}")

    report_path = Path(report_output)
    if not report_path.is_absolute():
        report_path = Path(__file__).resolve().parents[1] / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nWrote predictions: {predictions_output}")
    print(f"Wrote report: {report_output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RAG classifier on holdout examples.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--reference", default="data/reference_index_examples.csv")
    parser.add_argument("--holdout", default="data/holdout_examples.csv")
    parser.add_argument("--predictions-output", default="data/holdout_predictions.csv")
    parser.add_argument("--report-output", default="data/holdout_report.txt")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        config=args.config,
        reference_path=args.reference,
        holdout_path=args.holdout,
        predictions_output=args.predictions_output,
        report_output=args.report_output,
        limit=args.limit,
    )
