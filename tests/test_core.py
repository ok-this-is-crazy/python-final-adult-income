"""核心行为的轻量单元测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from income_analysis.config import AnalysisConfig, RAW_DIR
from income_analysis.data import AdultIncomeData, _convert_numeric, normalize_income, verify_raw_data
from income_analysis.exceptions import DataSchemaError, DataSourceError, ModelingError
from income_analysis.modeling import build_preprocessor, choose_threshold, evaluate_binary


class DataTests(unittest.TestCase):
    def test_normalize_income_handles_test_period(self) -> None:
        values = pd.Series([" <=50K", ">50K.", " <=50K.", " >50K"])
        self.assertEqual(normalize_income(values).tolist(), [0, 1, 0, 1])

    def test_unknown_or_missing_label_is_rejected(self) -> None:
        with self.assertRaises(DataSchemaError):
            normalize_income(pd.Series(["<=50K", "unknown"]))
        with self.assertRaises(DataSchemaError):
            normalize_income(pd.Series(["<=50K", None]))

    def test_invalid_numeric_text_is_rejected(self) -> None:
        frame = pd.DataFrame({
            "age": ["39", "abc"], "fnlwgt": ["100", "200"], "education-num": ["13", "9"],
            "capital-gain": ["0", "0"], "capital-loss": ["0", "0"], "hours-per-week": ["40", "40"],
        })
        with self.assertRaises(DataSchemaError):
            _convert_numeric(frame)

    def test_out_of_range_age_is_rejected(self) -> None:
        frame = pd.DataFrame({
            "age": ["39", "130"], "fnlwgt": ["100", "200"], "education-num": ["13", "9"],
            "capital-gain": ["0", "0"], "capital-loss": ["0", "0"], "hours-per-week": ["40", "40"],
        })
        with self.assertRaises(DataSchemaError):
            _convert_numeric(frame)

    def test_missing_source_directory_raises_source_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DataSourceError):
                verify_raw_data(Path(tmp))

    def test_real_dataset_quality_and_disjoint_split(self) -> None:
        data = AdultIncomeData(AnalysisConfig())
        bundle = data.prepare(save=False)
        self.assertEqual(bundle.quality["raw_rows"], 48842)
        self.assertEqual(bundle.quality["clean_rows"] + bundle.quality["duplicate_rows_removed"], 48842)
        self.assertEqual(set(bundle.quality["income_counts"]), {"0", "1"})
        split = data.split(bundle)
        self.assertEqual(len(split.X_train) + len(split.X_val) + len(split.X_test), len(bundle.clean))
        self.assertFalse(set(split.X_train.index) & set(split.X_val.index))
        self.assertFalse(set(split.X_train.index) & set(split.X_test.index))
        self.assertFalse(set(split.X_val.index) & set(split.X_test.index))
        self.assertEqual(list(split.X_test["sex"].unique()) != [], True)


class ModelingTests(unittest.TestCase):
    def test_threshold_and_confusion_metrics(self) -> None:
        y = pd.Series([0, 0, 1, 1])
        probability = np.array([0.1, 0.4, 0.6, 0.9])
        threshold, f1 = choose_threshold(y, probability)
        metrics = evaluate_binary(y, probability, threshold)
        self.assertEqual(metrics["confusion_matrix"], {"tn": 2, "fp": 0, "fn": 0, "tp": 2})
        self.assertAlmostEqual(metrics["f1"], 1.0)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertGreater(f1, 0.99)

    def test_dummy_like_prediction_has_zero_recall(self) -> None:
        y = pd.Series([0, 0, 1, 1])
        metrics = evaluate_binary(y, np.full(4, 0.2), 0.5)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1"], 0.0)

    def test_preprocessor_with_unseen_category(self) -> None:
        rows = [
            {"age": 30, "education-num": 10, "capital-gain": 0, "capital-loss": 0, "hours-per-week": 40,
             "workclass": "Private", "marital-status": "Never-married", "occupation": "Sales", "relationship": "Not-in-family",
             "race": "White", "sex": "Male", "native-country": "United-States"},
            {"age": 50, "education-num": 13, "capital-gain": 5000, "capital-loss": 0, "hours-per-week": 50,
             "workclass": "Self-emp", "marital-status": "Married-civ-spouse", "occupation": "Exec-managerial", "relationship": "Husband",
             "race": "White", "sex": "Male", "native-country": "United-States"},
        ]
        frame = pd.DataFrame(rows)
        X = frame[["age", "education-num", "capital-gain", "capital-loss", "hours-per-week", "workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]]
        pipe = Pipeline([("preprocess", build_preprocessor(True)), ("model", LogisticRegression(max_iter=1000))])
        pipe.fit(X, [0, 1])
        frame_unseen = X.iloc[[0]].copy()
        frame_unseen["native-country"] = "Never-seen-country"
        proba = pipe.predict_proba(frame_unseen)[:, 1]
        self.assertEqual(proba.shape, (1,))
        self.assertTrue(0.0 <= proba[0] <= 1.0)


if __name__ == "__main__":
    unittest.main()
