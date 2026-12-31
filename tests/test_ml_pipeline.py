import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_pipeline import (  # noqa: E402
    FEATURE_NAMES,
    FeatureStore,
    LogisticRegressionNumpy,
    accuracy_score,
    auc_score,
    run_pipeline,
    seed_synthetic_data,
    sigmoid,
    train_test_split,
)


class TestFeatureStore(unittest.TestCase):
    def test_seed_and_count(self):
        store = FeatureStore()
        seed_synthetic_data(store, n_customers=50)
        self.assertEqual(store.count("customers"), 50)
        self.assertGreater(store.count("orders"), 0)
        store.close()

    def test_sql_feature_extraction_shape_and_names(self):
        store = FeatureStore()
        seed_synthetic_data(store, n_customers=40)
        X, y, names = store.extract_features()
        self.assertEqual(X.shape, (40, len(FEATURE_NAMES)))
        self.assertEqual(names, FEATURE_NAMES)
        self.assertEqual(set(np.unique(y)) <= {0, 1}, True)
        store.close()

    def test_customer_without_orders_gets_zero_features(self):
        store = FeatureStore()
        store.add_customer(1, support_tickets=3, login_count=2, churned=1)
        X, y, _ = store.extract_features()
        self.assertEqual(X[0, 0], 0)      # order_count
        self.assertEqual(X[0, 1], 0.0)    # total_spend
        self.assertEqual(X[0, 3], 999)    # days_since_last_order sentinel
        self.assertEqual(y[0], 1)
        store.close()

    def test_unknown_table_rejected(self):
        store = FeatureStore()
        with self.assertRaises(ValueError):
            store.count("secrets")
        store.close()


class TestModelAndMetrics(unittest.TestCase):
    def test_sigmoid_bounds(self):
        values = sigmoid(np.array([-100.0, 0.0, 100.0]))
        self.assertAlmostEqual(values[1], 0.5)
        self.assertTrue(np.all((values >= 0) & (values <= 1)))

    def test_logistic_regression_learns_separable_data(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-2, 0.5, (60, 2)), rng.normal(2, 0.5, (60, 2))])
        y = np.array([0] * 60 + [1] * 60)
        model = LogisticRegressionNumpy().fit(X, y)
        self.assertGreater(accuracy_score(y, model.predict(X)), 0.95)
        self.assertLess(model.loss_history[-1], model.loss_history[0])

    def test_probabilities_in_unit_interval(self):
        store = FeatureStore()
        seed_synthetic_data(store, n_customers=80)
        X, y, _ = store.extract_features()
        probabilities = LogisticRegressionNumpy().fit(X, y).predict_proba(X)
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))
        store.close()

    def test_auc_perfect_and_reversed(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc_score(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_train_test_split_sizes(self):
        X = np.arange(100).reshape(100, 1).astype(float)
        y = np.arange(100) % 2
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_fraction=0.25)
        self.assertEqual((len(X_train), len(X_test)), (75, 25))
        self.assertEqual(len(y_train) + len(y_test), 100)


class TestPipeline(unittest.TestCase):
    def test_run_pipeline_metrics_and_json_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = str(Path(tmp) / "metrics.json")
            metrics = run_pipeline(metrics_path=metrics_path, n_customers=200)
            saved = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            self.assertEqual(saved["auc"], metrics["auc"])
            for key in ("accuracy", "auc", "feature_names", "coefficients",
                        "n_train", "n_test", "churn_rate"):
                self.assertIn(key, metrics)
            self.assertGreater(metrics["auc"], 0.7)
            self.assertEqual(set(metrics["coefficients"]), set(FEATURE_NAMES))


if __name__ == "__main__":
    unittest.main()
