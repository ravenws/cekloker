"""Shared training/serving logic: metrics, thresholds, leakage-free split, explanations."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.core import (
    build_features,
    choose_risk_thresholds,
    drop_exact_duplicates,
    evaluate_predictions,
    explain_linear_text,
    get_risk_tier,
    group_train_test_split,
    make_groups,
    sme_fairness_audit,
    threshold_for_recall,
    wilson_interval,
)


def toy_postings(n_groups: int = 40, per_group: int = 3) -> pd.DataFrame:
    rows = []
    for g in range(n_groups):
        fraud = int(g % 5 == 0)
        for i in range(per_group):
            rows.append(
                {
                    "title": f"title {g} {i}",
                    "company_profile": "" if fraud else f"company {g}",
                    "description": f"scam text {g}" if fraud else f"normal job {g} {i}",
                    "requirements": "",
                    "has_company_logo": 1 - fraud,
                    "fraudulent": fraud,
                }
            )
    return build_features(pd.DataFrame(rows))


def test_evaluate_predictions():
    m = evaluate_predictions("x", np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.4, 0.9]), threshold=0.5)
    assert (m["Fraud_Precision"], m["Fraud_Recall"], m["Accuracy"], m["Threshold"]) == (0.5, 0.5, 0.5, 0.5)


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(4, 36)
    assert lo == pytest.approx(0.044, abs=1e-3)
    assert hi == pytest.approx(0.253, abs=1e-3)
    assert wilson_interval(0, 0) == (0.0, 0.0)


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(20)].astype(int)
    p = np.r_[rng.uniform(0, 0.6, 200), rng.uniform(0.3, 1.0, 20)]
    return y, p


def test_threshold_reaches_target_recall(scores):
    y, p = scores
    t = threshold_for_recall(y, p, 0.85)
    assert np.mean(p[y == 1] >= t) >= 0.85


def test_tiers_are_ordered(scores):
    y, p = scores
    t = choose_risk_thresholds(y, p, 0.9)
    assert t["caution"] <= t["high"]
    assert get_risk_tier(t["high"], t) == "High Risk"
    assert get_risk_tier((t["caution"] + t["high"]) / 2, t) == "Caution"
    assert get_risk_tier(-1.0, t) == "Low Risk"


def test_duplicates_removed():
    df = toy_postings()
    deduped, n = drop_exact_duplicates(pd.concat([df, df], ignore_index=True))
    assert n == len(df) and len(deduped) == len(df)


def test_duplicate_detection_ignores_case_and_whitespace():
    df = build_features(pd.DataFrame({"title": ["Data  Entry", "data entry"], "description": ["Earn", "earn "]}))
    _, n = drop_exact_duplicates(df)
    assert n == 1


def test_group_split_has_no_shared_groups():
    train, test = group_train_test_split(toy_postings())
    assert set(make_groups(train)).isdisjoint(make_groups(test))
    assert test["fraudulent"].sum() > 0


def test_build_features_defaults():
    row = build_features(pd.DataFrame([{"title": "A", "company_profile": "  ", "description": "x" * 600}]))
    assert row.loc[0, "has_company_profile"] == 0
    assert row.loc[0, "is_short_posting"] == 0
    assert row.loc[0, "employment_type"] == "Unknown"
    assert row.loc[0, "telecommuting"] == 0


def test_fairness_audit_counts_only_legit_postings():
    df = toy_postings()
    report = sme_fairness_audit(df, df["fraudulent"].astype(float).values, 0.5)
    overall = report.iloc[0]
    assert overall["Legitimate_Count"] == int((df["fraudulent"] == 0).sum())
    assert overall["False_Positives"] == 0


def test_contributions_come_from_the_linear_model():
    df = pd.DataFrame(
        {
            "combined_text": ["pay admin fee now", "pay fee telegram", "sql dashboards team", "python sql team"] * 5,
            "y": [1, 1, 0, 0] * 5,
        }
    )
    pipe = Pipeline(
        [
            ("preprocessor", ColumnTransformer([("text", TfidfVectorizer(), "combined_text")])),
            ("classifier", LogisticRegression()),
        ]
    ).fit(df, df["y"])
    red, green = explain_linear_text(pipe, pd.DataFrame({"combined_text": ["pay fee sql"]}), min_abs=0.0)
    assert "fee" in set(red["Phrase"])
    assert "sql" in set(green["Phrase"])
