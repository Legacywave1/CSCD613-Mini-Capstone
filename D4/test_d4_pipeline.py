"""Fast offline checks for the D4 preprocessing pipeline."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from . import d4_pipeline as d4
else:
    import d4_pipeline as d4


class CropPipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(d4.SEED)
        self.y = np.repeat(np.arange(1, 8), np.arange(16, 23))
        self.X = rng.normal(size=(len(self.y), len(d4.PREDICTORS)))
        self.X[:, 0] += self.y * 4
        self.X[:, 1] = -self.X[:, 0]

    def test_splits_only_use_development_rows(self):
        train, test = d4.outer_split(self.y)
        coverage = np.zeros(len(self.y), dtype=int)
        for fit, valid in d4.make_cv().split(train, self.y[train]):
            self.assertFalse(np.intersect1d(train[fit], train[valid]).size)
            self.assertFalse(np.intersect1d(train[fit], test).size)
            coverage[train[valid]] += 1
        np.testing.assert_array_equal(coverage[train], 2)
        np.testing.assert_array_equal(coverage[test], 0)

    def test_training_only_scaling_and_selection(self):
        clf = DecisionTreeClassifier(random_state=d4.SEED)
        selected = d4.make_model_pipeline(clf)
        full = d4.make_model_pipeline(clf, select=None)
        for pipe in (selected, full):
            pipe.fit(self.X, self.y)
        self.assertFalse(hasattr(clf, "tree_"))
        pre = selected.named_steps["pre"]
        names = pre.get_feature_names_out()
        self.assertEqual(len(set(names)), 20)
        self.assertFalse({"f1", "f2"} <= set(names))
        Z = pre.transform(self.X)
        np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-6)
        self.assertLess(np.max(np.abs(np.corrcoef(Z.T)[np.triu_indices(20, 1)])), 0.95)

        shifted = self.X[:5] + 100
        all_values = full.named_steps["pre"].transform(shifted)
        self.assertEqual(all_values.shape, (5, 174))
        np.testing.assert_array_equal(pre.transform(shifted), all_values[:, pre.columns_])
        np.testing.assert_allclose(pre.scaler_.mean_, self.X.mean(axis=0))
        self.assertEqual(selected.predict(shifted).shape, (5,))
        refit = clone(selected).fit(self.X, self.y)
        np.testing.assert_array_equal(refit.named_steps["pre"].get_feature_names_out(), names)

    def test_schema_and_reference_file_rejected(self):
        frame = pd.DataFrame(self.X, columns=d4.PREDICTORS)
        pre = d4.CropPreprocessor(select=None).fit(frame)
        with self.assertRaises(ValueError):
            pre.transform(frame.iloc[:, ::-1])
        with self.assertRaises(ValueError):
            pre.fit(frame.assign(label=self.y))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop_ready.npz"
            np.savez(path, X_train=self.X[:, :20], y_train=self.y)
            with self.assertRaisesRegex(ValueError, "crop_clean_174"):
                d4.load_data(path)

    def test_invalid_zip_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / d4.ARCHIVE
            path.write_bytes(b"partial download")
            with self.assertRaisesRegex(ValueError, "checksum"):
                d4.load_data(path)

    def test_smote_reproducible_and_training_only(self):
        X = self.X[:, :20].astype(np.float32)
        original = X.copy()
        resampled, labels = d4.smote_training(X, self.y)
        np.testing.assert_array_equal(X, original)
        np.testing.assert_array_equal(resampled[:len(X)], X)
        np.testing.assert_array_equal(labels[:len(X)], self.y)
        np.testing.assert_array_equal(np.unique(labels, return_counts=True)[1], 22)
        np.testing.assert_array_equal(resampled, d4.smote_training(X, self.y)[0])
        with self.assertRaisesRegex(ValueError, "SMOTE"):
            d4.smote_training(X, self.y, k=16)


if __name__ == "__main__":
    unittest.main()
