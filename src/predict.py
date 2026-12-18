"""Lightweight TF-IDF inference helpers for Logistic Regression and LinearSVC."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

from src.preprocess import clean_text, compute_lexical_overlap, load_stopwords

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
IMAGES_DIR = PROJECT_ROOT / "images"

MODEL_SPECS = {
    "Logistic Regression": "logistic_regression_model.pkl",
    "Linear SVM": "svm_model.pkl",
}


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid to map LinearSVC margins to [0, 1]."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def load_bundle(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Load the TF-IDF vectorizer, stopwords, and lightweight linear classifiers."""
    artifacts_dir = Path(artifacts_dir)
    vec_path = artifacts_dir / "tfidf_vectorizer.pkl"
    if not vec_path.exists():
        raise FileNotFoundError(f"Missing vectorizer at {vec_path}.")

    with vec_path.open("rb") as f:
        vectorizer = pickle.load(f)

    stopwords = load_stopwords(artifacts_dir / "english_stopwords.pkl")

    models: dict[str, Any] = {}
    for display_name, filename in MODEL_SPECS.items():
        path = artifacts_dir / filename
        if path.exists():
            with path.open("rb") as f:
                models[display_name] = pickle.load(f)

    if not models:
        raise FileNotFoundError(f"No trained model files found in {artifacts_dir}.")

    return {
        "vectorizer": vectorizer,
        "stopwords": stopwords,
        "models": models,
    }


def predict_pair(
    question1: str,
    question2: str,
    bundle: dict[str, Any],
    model_name: str = "Logistic Regression",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Predict whether two questions are semantically duplicate."""
    from scipy.sparse import hstack

    q1_raw = str(question1 or "").strip()
    q2_raw = str(question2 or "").strip()
    if not q1_raw or not q2_raw:
        raise ValueError("Please enter both Question 1 and Question 2.")

    models: dict[str, Any] = bundle["models"]
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not available. Choose from: {', '.join(models)}.")

    stopwords = bundle["stopwords"]
    q1_clean = clean_text(q1_raw, stopwords=stopwords)
    q2_clean = clean_text(q2_raw, stopwords=stopwords)

    vectorizer = bundle["vectorizer"]
    X = hstack([vectorizer.transform([q1_clean]), vectorizer.transform([q2_clean])])

    model = models[model_name]
    is_calibrated = hasattr(model, "predict_proba")
    if is_calibrated:
        prob = float(model.predict_proba(X)[0, 1])
        score_note = "Calibrated class probability"
    else:
        margin = float(model.decision_function(X)[0])
        prob = sigmoid(margin)
        score_note = f"Sigmoid-scaled SVM margin (raw margin: {margin:+.3f})"

    overlap = compute_lexical_overlap(q1_clean, q2_clean)
    is_duplicate = prob >= threshold

    return {
        "model_name": model_name,
        "probability": round(prob, 4),
        "percentage": round(prob * 100.0, 1),
        "is_duplicate": is_duplicate,
        "label": "Duplicate Questions" if is_duplicate else "Not Duplicate",
        "score_note": score_note,
        "q1_clean": q1_clean,
        "q2_clean": q2_clean,
        **overlap,
    }


def predict_batch(
    df: Any,
    bundle: dict[str, Any],
    model_name: str = "Logistic Regression",
    threshold: float = 0.5,
) -> Any:
    """Score a DataFrame with ``question1`` and ``question2`` columns."""
    import numpy as np
    from scipy.sparse import hstack

    required = ("question1", "question2")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    models: dict[str, Any] = bundle["models"]
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not available.")

    sw = bundle["stopwords"]
    q1_clean = [clean_text(q, stopwords=sw) for q in df["question1"].fillna("")]
    q2_clean = [clean_text(q, stopwords=sw) for q in df["question2"].fillna("")]

    vec = bundle["vectorizer"]
    X = hstack([vec.transform(q1_clean), vec.transform(q2_clean)])

    model = models[model_name]
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    else:
        margins = np.asarray(model.decision_function(X), dtype=float)
        probs = np.array([sigmoid(float(m)) for m in margins], dtype=float)

    out = df.copy()
    out["duplicate_probability"] = np.round(probs, 4)
    out["duplicate_pct"] = np.round(probs * 100.0, 1)
    out["prediction"] = [
        "Duplicate" if float(p) >= threshold else "Not Duplicate" for p in probs
    ]
    return out
