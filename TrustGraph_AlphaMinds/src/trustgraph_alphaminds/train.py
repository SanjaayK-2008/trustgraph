"""Command-line entry point for training the baseline fraud classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from trustgraph_alphaminds.modeling import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/sample_transactions.csv"),
        help="Path to a labeled transactions CSV.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("artifacts/fraud_model.joblib"),
        help="Path where the trained model pipeline will be saved.",
    )
    args = parser.parse_args()

    if not args.data.is_file():
        parser.error(f"Training data file does not exist: {args.data}")

    model, metrics = train_model(pd.read_csv(args.data))
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_output)
    print(json.dumps({"metrics": metrics, "model": str(args.model_output)}, indent=2))


if __name__ == "__main__":
    main()
