"""Train lead scoring model with source-aware bias monitoring."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from parser import parse_campaign
from scoring import bias_report


FEATURE_COLUMNS = [
    "campaign_name",
    "city",
    "source",
    "product",
    "campaign_type",
    "intent_level",
    "lead_hour",
    "lead_dayofweek",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()

    parsed = f["campaign_name"].apply(parse_campaign).apply(pd.Series)
    f["campaign_type"] = parsed["campaign_type"]
    f["intent_level"] = parsed["intent_level"]

    f["timestamp"] = pd.to_datetime(f["timestamp"], errors="coerce")
    f["lead_hour"] = f["timestamp"].dt.hour.fillna(0).astype(int)
    f["lead_dayofweek"] = f["timestamp"].dt.dayofweek.fillna(0).astype(int)

    f["city"] = f["city"].fillna(parsed["city"])
    f["product"] = f["product"].fillna(parsed["product"])
    f["source"] = f["source"].fillna("UNKNOWN")
    f["show_status"] = f["show_status"].astype(int)

    return f


def build_pipeline() -> Pipeline:
    categorical_features = [
        "campaign_name",
        "city",
        "source",
        "product",
        "campaign_type",
        "intent_level",
    ]
    numeric_features = ["lead_hour", "lead_dayofweek"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_features,
            ),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced_subsample",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])


def train(data_path: str, model_path: str, metadata_path: str) -> Tuple[Pipeline, Dict]:
    df = pd.read_csv(data_path)
    required = {"lead_id", "campaign_name", "city", "timestamp", "source", "product", "show_status"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required fields: {sorted(missing)}")

    data = build_features(df)
    x = data[FEATURE_COLUMNS]
    y = data["show_status"]

    # Stratification preserves class ratio and reduces biased representation in splits.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    proba = pipeline.predict_proba(x_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    eval_frame = x_test.copy()
    eval_frame["pred_proba"] = proba
    source_bias = bias_report(eval_frame, source_column="source")

    trained_model = pipeline.named_steps["model"]
    feature_importance = {
        "top_feature_importance": sorted(
            [
                {
                    "feature": feature,
                    "importance": float(score),
                }
                for feature, score in zip(FEATURE_COLUMNS, trained_model.feature_importances_[: len(FEATURE_COLUMNS)])
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )[:10]
    }

    metadata = {
        "auc": round(float(auc), 4),
        "classification_report": classification_report(y_test, preds, output_dict=True),
        "bias": source_bias,
        "feature_importance": feature_importance,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }

    joblib.dump(pipeline, model_path)
    joblib.dump(metadata, metadata_path)
    return pipeline, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lead scoring model")
    parser.add_argument("--data", default="historical_leads.csv", help="Path to training CSV")
    parser.add_argument("--model", default="model.joblib", help="Path to output model artifact")
    parser.add_argument("--metadata", default="model_metadata.joblib", help="Path to output metadata artifact")
    args = parser.parse_args()

    _, metadata = train(args.data, args.model, args.metadata)
    print("Training complete")
    print(f"AUC: {metadata['auc']}")
    print(f"Source bias report: {metadata['bias']}")


if __name__ == "__main__":
    main()
