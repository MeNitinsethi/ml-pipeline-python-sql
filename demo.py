"""Run the full ML pipeline demo and print the metrics."""
import json
from src.ml_pipeline import run_pipeline

if __name__ == "__main__":
    metrics = run_pipeline(metrics_path="metrics.json")
    print(json.dumps(metrics, indent=2))
