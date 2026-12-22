from pathlib import Path
import unittest

import pandas as pd

from trustgraph_alphaminds.modeling import FEATURE_COLUMNS, train_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TrainModelTests(unittest.TestCase):
    def test_trains_pipeline_and_returns_finite_metrics(self) -> None:
        data = pd.read_csv(PROJECT_ROOT / "data" / "sample_transactions.csv")

        model, metrics = train_model(data)

        self.assertEqual(set(metrics), {"accuracy", "precision", "recall", "f1", "roc_auc"})
        self.assertTrue(all(0.0 <= value <= 1.0 for value in metrics.values()))
        predictions = model.predict(data[FEATURE_COLUMNS])
        self.assertEqual(len(predictions), len(data))

    def test_rejects_missing_required_columns(self) -> None:
        data = pd.DataFrame({"amount": [10.0]})

        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            train_model(data)

    def test_rejects_single_class_labels(self) -> None:
        data = pd.read_csv(PROJECT_ROOT / "data" / "sample_transactions.csv")
        data["is_fraud"] = 0

        with self.assertRaisesRegex(ValueError, "at least two examples of each class"):
            train_model(data)


if __name__ == "__main__":
    unittest.main()
