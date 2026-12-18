"""Unit tests for preprocessing, lexical overlap, sigmoid, and model inference."""

from __future__ import annotations

import math

import pandas as pd

from src.predict import load_bundle, predict_batch, predict_pair, sigmoid
from src.preprocess import clean_text, compute_lexical_overlap


def test_clean_text_handles_math_urls_and_stopwords():
    raw = "How do I solve [math]x^2+1[/math] using https://example.com in Python?"
    cleaned = clean_text(raw)
    assert "mathcontent" in cleaned
    assert "url" in cleaned
    assert "python" in cleaned
    assert "https" not in cleaned
    assert "?" not in cleaned


def test_lexical_overlap():
    ov = compute_lexical_overlap("learn python fast", "fastest way learn python")
    assert ov["shared_words"] == ["learn", "python"]
    assert ov["shared_count"] == 2
    assert 0.0 < ov["jaccard_similarity"] < 1.0


def test_sigmoid_stability():
    assert math.isclose(sigmoid(0.0), 0.5)
    assert sigmoid(100.0) > 0.9999
    assert sigmoid(-100.0) < 0.0001


def test_live_inference_both_models():
    bundle = load_bundle()
    assert "Logistic Regression" in bundle["models"]
    assert "Linear SVM" in bundle["models"]

    q1 = "How can I learn Python programming fast?"
    q2 = "What is the fastest way to learn Python?"
    for m_name in ("Logistic Regression", "Linear SVM"):
        res = predict_pair(q1, q2, bundle, model_name=m_name)
        assert 0.0 <= res["probability"] <= 1.0
        assert res["model_name"] == m_name
        assert res["shared_count"] >= 1


def test_batch_prediction_and_validation():
    bundle = load_bundle()
    df = pd.DataFrame(
        [
            {"question1": "Best laptop for coding?", "question2": "Which laptop is best for programming?"},
            {"question1": "How to bake bread?", "question2": "What is quantum computing?"},
        ]
    )
    scored = predict_batch(df, bundle, model_name="Logistic Regression")
    assert len(scored) == 2
    assert {"duplicate_probability", "duplicate_pct", "prediction"}.issubset(scored.columns)

    try:
        predict_pair("", "valid question", bundle)
    except ValueError:
        return
    raise AssertionError("Expected ValueError for empty Question 1")
