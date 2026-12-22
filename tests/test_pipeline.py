"""Synthetic regression tests; no competition data or network required."""
from unittest import TestCase, main

import numpy as np
import pandas as pd

from src.features import engineer_features
from src.models import make_pipeline
from src.validation import evaluate, fit_blend_weights, log_rmse


class TestPipeline(TestCase):
    def test_features_are_row_local(self):
        rows = pd.DataFrame({
            "MSSubClass": [20, 60], "TotalBsmtSF": [100, 200],
            "1stFlrSF": [500, 600], "2ndFlrSF": [0, 300],
            "GrLivArea": [500, 900], "OverallQual": [5, 7],
        })
        first = engineer_features(rows.iloc[[0]])
        both = engineer_features(rows).iloc[[0]]
        pd.testing.assert_frame_equal(first, both)
        self.assertEqual(first["TotalSF"].iloc[0], 600)
        self.assertEqual(first["MSSubClass"].iloc[0], "20")
        with self.assertRaises(ValueError):
            engineer_features(rows.assign(SalePrice=100000))

    def test_fit_only_training_statistics_and_unseen_category(self):
        train = pd.DataFrame({"LotArea": [1.0, 3.0, np.nan], "Neighborhood": ["A", "B", "A"]})
        held_out = pd.DataFrame({"LotArea": [1000000.0], "Neighborhood": ["NEW"]})
        pipeline = make_pipeline("ridge")
        pipeline.fit(train, np.array([10.0, 11.0, 12.0]))
        num = pipeline.named_steps["preprocess"].named_transformers_["numeric"]
        median_before = num.named_steps["impute"].statistics_.copy()
        np.testing.assert_allclose(median_before[0], 2.0)
        pred = pipeline.predict(held_out)
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_array_equal(num.named_steps["impute"].statistics_, median_before)
        categories = pipeline.named_steps["preprocess"].named_transformers_["categorical"].named_steps["encode"].categories_
        self.assertNotIn("NEW", categories[0])

    def test_nonnegative_blend_constraint(self):
        base = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [4.0, 5.0]])
        y = base[:, 0]
        weights, status = fit_blend_weights(base, y)
        self.assertEqual(status, "optimized")
        self.assertTrue((weights >= 0).all())
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertLess(log_rmse(y, base @ weights), 0.00001)

    def test_nested_outer_coverage(self):
        X = pd.DataFrame({"LotArea": np.arange(1, 16, dtype=float),
                          "Neighborhood": ["A", "B", "C"] * 5})
        y = 10 + np.linspace(0, 1, len(X))
        result = evaluate(X, y, ("ridge", "lasso"), outer_folds=3, inner_folds=2,
                          seed=42, blend="nested", progress=False)
        self.assertEqual(result["base_oof"].shape, (15, 2))
        self.assertTrue(np.isfinite(result["blend_oof"]).all())
        self.assertEqual(set(result["fold_ids"]), {1, 2, 3})
        self.assertEqual(len(result["weight_records"]), 3)
        self.assertIn("nested_blend", result["metrics"])
        for record in result["weight_records"]:
            self.assertAlmostEqual(record["ridge"] + record["lasso"], 1.0)
        # Each outer held-out score must reflect its own inner-derived weights.
        for record in result["weight_records"]:
            mask = result["fold_ids"] == record["fold"]
            expected = result["base_oof"][mask] @ [record["ridge"], record["lasso"]]
            np.testing.assert_allclose(result["blend_oof"][mask], expected)

    def test_outer_labels_cannot_change_its_predictions_or_weights(self):
        X = pd.DataFrame({"LotArea": np.arange(1, 19, dtype=float),
                          "Neighborhood": ["A", "B", "C"] * 6})
        y = 10 + np.linspace(0, 1, len(X))
        kwargs = dict(model_names=("ridge", "lasso"), outer_folds=3, inner_folds=2,
                      seed=42, blend="nested", progress=False)
        first = evaluate(X, y, **kwargs)
        held_out = first["fold_ids"] == 1
        perturbed = y.copy()
        perturbed[held_out] += 50
        second = evaluate(X, perturbed, **kwargs)
        np.testing.assert_array_equal(first["fold_ids"], second["fold_ids"])
        np.testing.assert_allclose(first["base_oof"][held_out], second["base_oof"][held_out])
        np.testing.assert_allclose(first["blend_oof"][held_out], second["blend_oof"][held_out])
        for model in ("ridge", "lasso"):
            self.assertAlmostEqual(first["weight_records"][0][model],
                                   second["weight_records"][0][model])


if __name__ == "__main__":
    main()
