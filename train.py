"""Train and compare models, then save the best one.

The validation season picks the features, the model and the cutoff.
The test season is scored once, at the end. Every run is logged to MLflow.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import DATA_PATH, HISTORY, TARGET, add_history, load_data, split_by_season

FEATURE_SETS = {
    "history_only": ["position"],
    "history_and_diagnosis": ["position", "injury"],
}


def candidate_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42
        ),
    }


def build_pipeline(classifier, categorical):
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), HISTORY),
            # Rare diagnoses share one column, and unseen ones are treated the same way.
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False
                ),
                categorical,
            ),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("classifier", classifier)])


def choose_threshold(y, scores):
    """Return the cutoff with the best F1. Call this with validation data, never test data."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def ranking_metrics(y, scores):
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
    }


def cutoff_metrics(y, flagged):
    return {
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged)),
        "f1": float(f1_score(y, flagged)),
        "share_flagged": float(np.mean(flagged)),
    }


def main(data_path=DATA_PATH, model_path="model.joblib", report_path="reports/metrics.json"):
    data_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    train, validation, test = split_by_season(add_history(load_data(data_path)))
    print(f"train {len(train)}, validation {len(validation)}, test {len(test)}")

    results, fitted = {}, {}
    for set_name, categorical in FEATURE_SETS.items():
        columns = HISTORY + categorical
        for model_name, classifier in candidate_models().items():
            name = f"{set_name}/{model_name}"
            with mlflow.start_run(run_name=name):
                pipeline = build_pipeline(classifier, categorical)
                pipeline.fit(train[columns], train[TARGET])
                scores = pipeline.predict_proba(validation[columns])[:, 1]
                results[name] = ranking_metrics(validation[TARGET], scores)
                fitted[name] = (pipeline, columns, scores)
                mlflow.log_params(
                    {"features": set_name, "model": model_name, "data_sha256": data_hash}
                )
                mlflow.log_metrics({f"validation_{k}": v for k, v in results[name].items()})
            print(name, {k: round(v, 3) for k, v in results[name].items()})

    best = max(results, key=lambda name: results[name]["pr_auc"])
    pipeline, columns, validation_scores = fitted[best]
    threshold = choose_threshold(validation[TARGET], validation_scores)

    test_scores = pipeline.predict_proba(test[columns])[:, 1]
    report = {
        "data_sha256": data_hash,
        "rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "validation": results,
        "selected": best,
        "threshold": threshold,
        "test": {
            **ranking_metrics(test[TARGET], test_scores),
            **cutoff_metrics(test[TARGET], test_scores >= threshold),
        },
        "test_if_everyone_flagged": cutoff_metrics(test[TARGET], np.ones(len(test), dtype=int)),
    }

    joblib.dump({"pipeline": pipeline, "columns": columns, "threshold": threshold}, model_path)
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2) + "\n")

    with mlflow.start_run(run_name="selected_model"):
        mlflow.log_params({"selected": best, "threshold": threshold, "data_sha256": data_hash})
        mlflow.log_metrics({f"test_{k}": v for k, v in report["test"].items()})
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(report_path)

    print("selected:", best, "cutoff:", round(threshold, 3))
    print("test:", {k: round(v, 3) for k, v in report["test"].items()})
    print("flag everyone:", {k: round(v, 3) for k, v in report["test_if_everyone_flagged"].items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DATA_PATH)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("injurylens")
    main(parser.parse_args().data)
