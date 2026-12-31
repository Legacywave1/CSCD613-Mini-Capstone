"""Exercise Stage 3 offline with seven synthetic crops and no private data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import f1_score

if __package__:
    from . import d4_training as training
else:
    import d4_training as training


class TrainingTest(unittest.TestCase):
    def test_matched_designs_and_inner_winner(self):
        rng = np.random.default_rng(10)
        y = np.repeat(np.arange(1, 8), np.arange(210, 280, 10))
        train = np.arange(len(y))
        valid = len(y) + np.arange(140)
        y = np.r_[y, np.repeat(np.arange(1, 8), 20)]
        x = rng.normal(size=(len(y), 174))
        x[:, :10] += y[:, None]
        x[valid] += 3
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            training, LOCAL=Path(tmp), INNER_TRAIN=600, INNER_VALID=300
        ):
            key = "R1F1"
            training.prepare(key, x, y, (train, valid), 1)
            folder = Path(tmp) / key
            selected = json.loads((folder / "prep.json").read_text())["selected"]["outer"]
            cols = [training.d4.PREDICTORS.index(name) for name in selected]
            all_x, all_y, all_v, target = training.matrices(key, "outer", "A", len(train))
            np.testing.assert_array_equal(target, y[valid])
            np.testing.assert_array_equal(all_y, y[train])
            np.testing.assert_allclose(all_x.mean(0), 0, atol=1e-5)
            self.assertGreater(all_v.mean(), 2)
            for variant, (width, balanced) in training.VARIANTS.items():
                z, labels, v, val_y = training.matrices(key, "outer", variant, len(train))
                np.testing.assert_array_equal(val_y, target)
                np.testing.assert_array_equal(v, all_v if width == 174 else all_v[:, cols])
                np.testing.assert_array_equal(z[:len(train)], all_x if width == 174 else all_x[:, cols])
                self.assertEqual(len(labels), 7*270 if balanced else len(train))

            training.train_group([key], ["B"], 1)
            for code in training.GRID:
                result = json.loads((folder / f"B_{code}.json").read_text())
                best = max(result["tuning"], key=lambda trial: trial["macro_f1"])
                self.assertEqual(result["score"]["trial"], best["trial"])
                prob = np.load(folder / f"B_{code}.npy")
                np.testing.assert_allclose(prob.sum(1), 1, atol=1e-6)
                self.assertAlmostEqual(result["score"]["macro_f1"],
                                       f1_score(target, training.CODES[prob.argmax(1)], average="macro"))


if __name__ == "__main__":
    unittest.main()
