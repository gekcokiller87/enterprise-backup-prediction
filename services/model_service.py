"""Model loading, validation, and prediction utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

FEATURES = ["Backup_Type", "Workload_Type", "Day_Of_Week", "Backup_Size_GB", "Throughput_MBps", "Compression_Ratio", "Backup_Hour", "Weekend"]
CATEGORICAL_FEATURES = ["Backup_Type", "Workload_Type", "Day_Of_Week"]
NUMERIC_FEATURES = ["Backup_Size_GB", "Throughput_MBps", "Compression_Ratio", "Backup_Hour", "Weekend"]


@st.cache_resource(show_spinner="Loading trained model…")
def load_model() -> Any:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    trained_features = list(getattr(model, "feature_names_in_", FEATURES))
    if trained_features != FEATURES:
        raise ValueError(f"Model schema mismatch. Expected {FEATURES}, received {trained_features}.")
    return model


@st.cache_data
def load_metadata() -> dict[str, Any]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_metrics() -> dict[str, Any]:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_reference_data() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "backup_jobs_model_ready.csv")


def validate_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    missing = [column for column in FEATURES if column not in frame.columns]
    if missing:
        return frame, [f"Missing required columns: {', '.join(missing)}"]
    clean = frame.loc[:, FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        clean[column] = clean[column].astype("string").str.strip()
        if clean[column].isna().any() or (clean[column] == "").any():
            errors.append(f"{column} contains blank values.")
    for column in NUMERIC_FEATURES:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
        if clean[column].isna().any():
            errors.append(f"{column} contains missing or non-numeric values.")
    if not errors:
        if ((clean["Backup_Hour"] < 0) | (clean["Backup_Hour"] > 23)).any():
            errors.append("Backup_Hour must be between 0 and 23.")
        if (~clean["Weekend"].isin([0, 1])).any():
            errors.append("Weekend must contain only 0 or 1.")
        for column in ["Backup_Size_GB", "Throughput_MBps", "Compression_Ratio"]:
            if (clean[column] < 0).any():
                errors.append(f"{column} cannot contain negative values.")
    return clean, errors


def predict(frame: pd.DataFrame) -> pd.DataFrame:
    clean, errors = validate_frame(frame)
    if errors:
        raise ValueError(" ".join(errors))
    model = load_model()
    labels = np.asarray(model.predict(clean), dtype=int)
    probabilities = model.predict_proba(clean)
    failure_probability = probabilities[:, list(model.classes_).index(1)]
    output = clean.copy()
    output["Prediction"] = np.where(labels == 1, "Failed", "Success")
    output["Failure_Probability"] = failure_probability
    output["Success_Probability"] = 1.0 - failure_probability
    output["Risk_Level"] = pd.cut(failure_probability, bins=[-0.01, 0.30, 0.70, 1.0], labels=["Low", "Medium", "High"]).astype("string")
    return output


def sample_template() -> pd.DataFrame:
    return load_reference_data().loc[:, FEATURES].head(5).copy()
