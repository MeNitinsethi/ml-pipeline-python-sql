# ML Pipeline with Python and SQL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/ml-pipeline-python-sql/blob/main/notebook.ipynb)

A complete, beginner-friendly machine learning pipeline in pure Python
(standard library + NumPy only): raw customer events live in a SQLite
feature store, SQL extracts one feature row per customer, a logistic
regression model written from scratch in NumPy learns to predict churn,
and the pipeline reports accuracy and AUC and saves the metrics as JSON.

## The layman story

Imagine a shop owner who wants to know which customers are about to stop
coming. The shop's notebook (the database) has every order ever placed.
First, someone summarises each customer on one index card: how many orders,
how much spent, how long since the last visit, how many complaints, how
often they walk in. That summarising step is the **SQL feature extraction**,
and the box of index cards is the **feature store**. Then a trainee studies
old cards where the outcome is already known ("this one left, this one
stayed") and learns the pattern. That trainee is the **logistic regression
model**. Finally the owner tests the trainee on cards the trainee has never
seen, to check the predictions are genuinely good. That is the
**held-out test set with accuracy and AUC**.

## Why this is used

- Real ML work is mostly data plumbing: getting trustworthy features out of
  databases in a repeatable way. This project shows that whole loop.
- SQL aggregation (`COUNT`, `SUM`, `AVG`, `MIN`, `GROUP BY`, `LEFT JOIN`)
  is how features are built in most companies before any model exists.
- Writing logistic regression by hand (sigmoid, gradient descent,
  standardisation) removes the "magic library" feeling.
- AUC and accuracy together teach honest evaluation: ranking quality and
  plain correctness are different things.

## Where else this is usable

- Churn prediction for subscriptions, telecom, banking and apps.
- Lead scoring, fraud flags, loan default risk, patient readmission risk:
  any yes/no question where history lives in SQL tables.
- The same stage pattern (ingest, features, train, evaluate, save metrics)
  scales up to scheduled pipelines and feature stores in production.

## How to explain this project (interview story)

"I built an end-to-end churn pipeline. Raw customers and orders sit in
SQLite, which acts as a small feature store. One SQL query with a LEFT JOIN
and GROUP BY produces six features per customer, including customers with
zero orders. I standardised the features and trained logistic regression
with gradient descent in NumPy, no scikit-learn. I evaluated on a held-out
test split using accuracy and a from-scratch AUC, and the pipeline logs
each stage and saves metrics plus coefficients to JSON, so the run is
reproducible and auditable."

Good follow-ups to be ready for: why standardise, why AUC in addition to
accuracy, what the coefficient signs mean, and what you would change with
real data (time-based split, class imbalance handling, scheduled retraining).

## Roadmap of the code

1. `FeatureStore` - SQLite tables for customers and orders.
2. `seed_synthetic_data` - deterministic synthetic data with a learnable
   churn rule.
3. `extract_features` - the SQL feature query.
4. `LogisticRegressionNumpy` - sigmoid + gradient descent + L2.
5. `accuracy_score`, `auc_score`, `train_test_split` - honest evaluation.
6. `run_pipeline` - the four logged stages, metrics dict + JSON file.

## Run it

```bash
pip install -r requirements.txt
python demo.py            # full pipeline, prints and saves metrics.json
python -m pytest tests/   # or: python -m unittest discover tests
```

Or open `notebook.ipynb` - it contains the full standalone code, a live
demo and saved outputs, and runs top to bottom in Google Colab.

## Project structure

```
ml-pipeline-python-sql/
├── README.md
├── notebook.ipynb        # full standalone code + executed demo
├── demo.py
├── requirements.txt      # numpy only
├── src/
│   ├── __init__.py
│   └── ml_pipeline.py
└── tests/
    └── test_ml_pipeline.py
```

Original code written for learning. No paid APIs, no copied code.
