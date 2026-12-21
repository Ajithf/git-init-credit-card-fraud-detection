"""Synthetic workflow checks; no real transaction records are needed."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from feature_engineering import engineer_and_select_features
from preprocess_dataset import EXPECTED_COLUMNS, load_and_clean, prepare_dataset
from train_models import evaluate_baselines


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "transactions.csv"
        rng = np.random.default_rng(42)
        data = pd.DataFrame(rng.normal(size=(120, 30)), columns=EXPECTED_COLUMNS[:-1])
        data["Class"] = np.repeat([0, 1], [96, 24])
        data.loc[data["Class"] == 1, "V1"] += 3
        self.data = pd.concat([data, data.iloc[:2]], ignore_index=True)
        self.data.to_csv(self.path, index=False)

    def test_cleaning_and_split(self):
        first = prepare_dataset(self.path)
        second = prepare_dataset(self.path)
        self.assertEqual(first.original_rows, 122)
        self.assertEqual(first.duplicate_rows_removed, 2)
        self.assertEqual(len(first.X_train) + len(first.X_test), 120)
        self.assertEqual(set(first.y_train.unique()), {0, 1})
        self.assertEqual(set(first.y_test.unique()), {0, 1})
        self.assertTrue(first.X_train.index.intersection(first.X_test.index).empty)
        self.assertTrue(first.X_train.equals(second.X_train))
        self.assertNotIn("Class", first.X_train.columns)

    def test_missing_values_rejected(self):
        data = self.data.copy()
        data.loc[0, "Amount"] = np.nan
        data.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Missing values"):
            load_and_clean(self.path)

    def test_invalid_schema_rejected(self):
        self.data.drop(columns="V1").to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "Invalid dataset schema"):
            load_and_clean(self.path)

    def test_scaler_and_selector_fit_training_only(self):
        split = prepare_dataset(self.path)
        result = engineer_and_select_features(split.X_train, split.y_train, split.X_test)
        modified = engineer_and_select_features(split.X_train, split.y_train,
                                                split.X_test + 10000)
        np.testing.assert_allclose(result.scaler.mean_, split.X_train.mean().to_numpy())
        self.assertEqual(result.selected_features, modified.selected_features)
        np.testing.assert_allclose(result.X_train_selected, modified.X_train_selected)
        self.assertEqual(result.X_test_selected.shape, (len(split.X_test), 15))

    def test_model_evaluation_exports_aggregate_metrics(self):
        output = Path(self.tmp.name) / "results"
        results = evaluate_baselines(self.path, output, trees=4, jobs=1)
        self.assertEqual(len(results), 2)
        self.assertTrue((results[["tn", "fp", "fn", "tp"]].sum(axis=1) == 24).all())
        self.assertTrue((output / "metrics.csv").is_file())
        self.assertTrue((output / "run_metadata.json").is_file())


if __name__ == "__main__":
    unittest.main()
