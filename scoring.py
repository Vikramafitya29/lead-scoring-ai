"""Scoring service and bias diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from parser import parse_campaign


@dataclass
class ScoringArtifacts:
    pipeline: Any
    metadata: Dict[str, Any]


class LeadScorer:
    def __init__(self, model_path: str = "model.joblib", metadata_path: str = "model_metadata.joblib"):
        model_file = Path(model_path)
        metadata_file = Path(metadata_path)
        if not model_file.exists() or not metadata_file.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run train_model.py first to generate model.joblib and model_metadata.joblib"
            )
        self.pipeline = joblib.load(model_file)
        self.metadata = joblib.load(metadata_file)

    @staticmethod
    def _prepare_input(campaign_name: str, timestamp: str, city: str | None) -> pd.DataFrame:
        parsed = parse_campaign(campaign_name)
        ts = pd.to_datetime(timestamp)
        inferred_city = city if city else parsed["city"]
        row = {
            "campaign_name": campaign_name,
            "city": inferred_city,
            "timestamp": ts,
            "source": "UNKNOWN",
            "product": parsed["product"],
            "campaign_type": parsed["campaign_type"],
            "intent_level": parsed["intent_level"],
            "lead_hour": ts.hour,
            "lead_dayofweek": ts.dayofweek,
        }
        return pd.DataFrame([row])

    def score(self, campaign_name: str, timestamp: str, city: str | None = None) -> Dict[str, Any]:
        features = self._prepare_input(campaign_name, timestamp, city)
        probability = float(self.pipeline.predict_proba(features)[0, 1])
        score = int(np.clip(round(probability * 100), 0, 100))
        return {
            "score": score,
            "probability": round(probability, 4),
            "generated_at": datetime.utcnow().isoformat() + "Z",
        }


def bias_report(eval_frame: pd.DataFrame, source_column: str = "source") -> Dict[str, Any]:
    """Detect source-level prediction drift; smaller deltas indicate reduced source bias."""
    frame = eval_frame.copy()
    source_means = frame.groupby(source_column)["pred_proba"].mean().to_dict()
    if not source_means:
        return {"group_probability_means": {}, "max_probability_gap": 0.0}

    vals = list(source_means.values())
    max_gap = float(max(vals) - min(vals)) if len(vals) > 1 else 0.0
    return {
        "group_probability_means": {k: round(float(v), 4) for k, v in source_means.items()},
        "max_probability_gap": round(max_gap, 4),
    }
