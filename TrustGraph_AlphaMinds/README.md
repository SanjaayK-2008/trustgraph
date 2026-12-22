# TrustGraph_AlphaMinds

A Python starter project for experimenting with machine-learning-based financial transaction fraud detection.

## Quick start

From this directory, create and activate a virtual environment, then install the project:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Train the baseline model on the included synthetic dataset:

```powershell
python -m trustgraph_alphaminds.train
```

The command prints holdout metrics and saves the trained pipeline to `artifacts/fraud_model.joblib`.
To use another CSV:

```powershell
python -m trustgraph_alphaminds.train --data path\to\transactions.csv --model-output artifacts\fraud_model.joblib
```

## Dataset format

The CSV must contain these columns:

| Column | Type | Description |
| --- | --- | --- |
| `transaction_id` | string | Transaction identifier; intentionally excluded from model features |
| `amount` | number | Transaction amount |
| `merchant_category` | string | Merchant category |
| `country` | string | Transaction country |
| `hour` | integer | Hour of transaction, from 0 to 23 |
| `is_fraud` | 0 or 1 | Historical fraud label |

The included data is synthetic and is only for demonstrating the workflow. Do not put real customer or payment data in the repository.

## Project status and limitations

This is an experimentation starter, not a production fraud system. The baseline uses a random stratified holdout and logistic regression; it does not address temporal drift, label delay, decision thresholds, calibration, privacy, fairness, or operational monitoring. Evaluate with appropriately time-based validation and domain review before considering real-world use. Model predictions must not be treated as a final decision without suitable human and compliance oversight.

Run tests with:

```powershell
python -m unittest discover -s tests
```
