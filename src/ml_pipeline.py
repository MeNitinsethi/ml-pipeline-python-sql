"""A beginner machine learning pipeline: SQL feature store to trained model.

The story in one line: raw customer events live in a small SQLite database,
SQL turns those events into one feature row per customer, and a logistic
regression model written in NumPy learns to predict who is likely to churn.

Only the Python standard library and NumPy are used. No paid APIs, no
scikit-learn: every step is visible so a beginner can read and explain it.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "order_count",
    "total_spend",
    "avg_order_value",
    "days_since_last_order",
    "support_tickets",
    "login_count",
]


# --------------------------------------------------------------------------
# Stage 1: the feature store (SQLite)
# --------------------------------------------------------------------------
class FeatureStore:
    """A tiny feature store backed by SQLite.

    A feature store is simply a trusted place where the inputs a model
    needs are prepared once and reused, instead of every script recomputing
    them differently. Here two raw tables (customers, orders) plus activity
    counters are stored, and SQL does the aggregation.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id INTEGER PRIMARY KEY,
                support_tickets INTEGER NOT NULL,
                login_count INTEGER NOT NULL,
                churned INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                amount REAL NOT NULL,
                days_ago INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()

    def add_customer(self, customer_id, support_tickets, login_count, churned):
        self.conn.execute(
            "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?)",
            (int(customer_id), int(support_tickets), int(login_count), int(churned)),
        )
        self.conn.commit()

    def add_order(self, order_id, customer_id, amount, days_ago):
        self.conn.execute(
            "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?)",
            (int(order_id), int(customer_id), float(amount), int(days_ago)),
        )
        self.conn.commit()

    def count(self, table: str) -> int:
        if table not in {"customers", "orders"}:
            raise ValueError(f"unknown table: {table}")
        row = self.conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])

    def extract_features(self):
        """Run the SQL feature extraction query.

        Returns (X, y, feature_names): one row per customer, the churn
        label, and the column names in the same order as X's columns.
        Customers with no orders still appear (LEFT JOIN) with zeros.
        """
        query = """
            SELECT
                c.customer_id,
                COUNT(o.order_id)              AS order_count,
                COALESCE(SUM(o.amount), 0.0)   AS total_spend,
                COALESCE(AVG(o.amount), 0.0)   AS avg_order_value,
                COALESCE(MIN(o.days_ago), 999) AS days_since_last_order,
                c.support_tickets              AS support_tickets,
                c.login_count                  AS login_count,
                c.churned                      AS churned
            FROM customers c
            LEFT JOIN orders o ON o.customer_id = c.customer_id
            GROUP BY c.customer_id
            ORDER BY c.customer_id
        """
        rows = self.conn.execute(query).fetchall()
        if not rows:
            return np.empty((0, len(FEATURE_NAMES))), np.empty((0,)), list(FEATURE_NAMES)
        X = np.array([[float(r[name]) for name in FEATURE_NAMES] for r in rows])
        y = np.array([int(r["churned"]) for r in rows])
        return X, y, list(FEATURE_NAMES)

    def close(self) -> None:
        self.conn.close()


def seed_synthetic_data(store: FeatureStore, n_customers: int = 300, seed: int = 42) -> None:
    """Fill the store with deterministic synthetic customers and orders.

    Churn is generated from a simple, honest rule the model can discover:
    customers who order rarely, spend little, have not ordered recently,
    open many support tickets and log in rarely are more likely to churn.
    """
    rng = np.random.default_rng(seed)
    order_id = 1
    for customer_id in range(1, n_customers + 1):
        engagement = rng.normal(0.0, 1.0)
        n_orders = max(0, int(round(6 + 4 * engagement + rng.normal(0, 2))))
        support_tickets = max(0, int(round(2 - engagement + rng.normal(0, 1.5))))
        login_count = max(0, int(round(20 + 12 * engagement + rng.normal(0, 6))))
        recency = int(np.clip(45 - 35 * engagement + rng.normal(0, 15), 0, 180))
        churn_probability = 1.0 / (1.0 + np.exp(1.6 * engagement))
        churned = int(rng.random() < churn_probability)
        store.add_customer(customer_id, support_tickets, login_count, churned)
        for _ in range(n_orders):
            amount = float(max(5.0, rng.normal(60 + 25 * engagement, 20)))
            days_ago = int(np.clip(recency + rng.integers(0, 120), 0, 365))
            store.add_order(order_id, customer_id, round(amount, 2), days_ago)
            order_id += 1


# --------------------------------------------------------------------------
# Stage 2: the model (logistic regression in NumPy)
# --------------------------------------------------------------------------
def sigmoid(z):
    """Numerically stable sigmoid."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


class LogisticRegressionNumpy:
    """Logistic regression trained with plain gradient descent."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 800, l2: float = 0.001):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.weights = None
        self.bias = 0.0
        self.mean_ = None
        self.scale_ = None
        self.loss_history: list[float] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        # Standardise so every feature is on a similar scale; gradient
        # descent behaves badly when one column is in thousands and
        # another is in single digits.
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        n, n_features = Xs.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.loss_history = []
        for _ in range(self.epochs):
            predictions = sigmoid(Xs @ self.weights + self.bias)
            error = predictions - y
            grad_w = (Xs.T @ error) / n + self.l2 * self.weights
            grad_b = error.mean()
            self.weights -= self.learning_rate * grad_w
            self.bias -= self.learning_rate * grad_b
            clipped = np.clip(predictions, 1e-9, 1 - 1e-9)
            loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
            self.loss_history.append(float(loss))
        return self

    def predict_proba(self, X):
        if self.weights is None:
            raise RuntimeError("model is not fitted yet")
        X = np.asarray(X, dtype=float)
        Xs = (X - self.mean_) / self.scale_
        return sigmoid(Xs @ self.weights + self.bias)

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# --------------------------------------------------------------------------
# Stage 3: evaluation
# --------------------------------------------------------------------------
def accuracy_score(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("cannot score an empty array")
    return float(np.mean(y_true == y_pred))


def auc_score(y_true, y_score) -> float:
    """Area under the ROC curve via the rank (Mann-Whitney) method.

    AUC answers: if I pick one random churner and one random non-churner,
    how often does the model give the churner the higher risk score?
    0.5 is guessing, 1.0 is perfect ranking.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    positives = y_score[y_true == 1]
    negatives = y_score[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError("AUC needs at least one positive and one negative")
    wins = 0.0
    for p in positives:
        wins += float(np.sum(p > negatives)) + 0.5 * float(np.sum(p == negatives))
    return wins / (len(positives) * len(negatives))


def train_test_split(X, y, test_fraction: float = 0.25, seed: int = 7):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    n_test = max(1, int(round(len(X) * test_fraction)))
    test_idx, train_idx = indices[:n_test], indices[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


# --------------------------------------------------------------------------
# Stage 4: the pipeline that ties it together
# --------------------------------------------------------------------------
def run_pipeline(db_path: str = ":memory:", metrics_path: str | None = None,
                 n_customers: int = 300, seed: int = 42) -> dict:
    """Run every stage end to end and return (and optionally save) metrics."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store = FeatureStore(db_path)
    try:
        logger.info("Stage 1/4: seeding feature store with synthetic data")
        seed_synthetic_data(store, n_customers=n_customers, seed=seed)
        logger.info("  customers=%d orders=%d", store.count("customers"), store.count("orders"))

        logger.info("Stage 2/4: extracting features with SQL")
        X, y, feature_names = store.extract_features()
        logger.info("  feature matrix %s, churn rate %.3f", X.shape, float(y.mean()))

        logger.info("Stage 3/4: training logistic regression (NumPy)")
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        model = LogisticRegressionNumpy().fit(X_train, y_train)

        logger.info("Stage 4/4: evaluating on the held-out test set")
        probabilities = model.predict_proba(X_test)
        metrics = {
            "n_customers": int(len(X)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "feature_names": feature_names,
            "churn_rate": round(float(y.mean()), 4),
            "accuracy": round(accuracy_score(y_test, model.predict(X_test)), 4),
            "auc": round(auc_score(y_test, probabilities), 4),
            "final_training_loss": round(model.loss_history[-1], 4),
            "coefficients": {
                name: round(float(w), 4)
                for name, w in zip(feature_names, model.weights)
            },
        }
        logger.info("  accuracy=%.4f auc=%.4f", metrics["accuracy"], metrics["auc"])
        if metrics_path:
            Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            logger.info("  metrics saved to %s", metrics_path)
        return metrics
    finally:
        store.close()


if __name__ == "__main__":
    print(json.dumps(run_pipeline(metrics_path="metrics.json"), indent=2))
