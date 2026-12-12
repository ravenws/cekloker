"""End-to-end checks of the shipped model artefact and the Streamlit app."""

import io
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.core import build_features, get_risk_tier

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


@pytest.fixture(scope="module")
def served():
    metadata = json.loads((ROOT / "models" / "metadata.json").read_text())
    model = joblib.load(ROOT / "models" / "served_model.joblib")
    return model, metadata["risk_thresholds"][metadata["served_model"]]


def test_served_model_loads_and_ranks_presets(served):
    import app

    model, thresholds = served
    df = build_features(pd.DataFrame([app.PRESETS["Normal Job"], app.PRESETS["Scam Job"]]))
    normal, scam = model.predict_proba(df)[:, 1]
    assert scam > normal
    assert get_risk_tier(scam, thresholds) == "High Risk"
    assert 0 < thresholds["caution"] < thresholds["high"] < 1


def test_auth_rate_limiter_lockout_and_expiry():
    import app

    limiter = app.AuthRateLimiter(max_attempts=2, lockout_seconds=10)
    assert limiter.record_failure(now=0) == 0.0
    assert limiter.record_failure(now=1) == 10.0
    assert limiter.remaining_lockout_seconds(now=5) == 6.0
    assert limiter.remaining_lockout_seconds(now=12) == 0.0


def test_excel_formula_injection_is_neutralised():
    import app

    out = app._excel_safe(pd.Series(['=HYPERLINK("x")', "Data Analyst", "+62 call", "@sum"]))
    assert out.tolist() == ['\'=HYPERLINK("x")', "Data Analyst", "'+62 call", "'@sum"]


def test_batch_scoring_on_sample(served):
    import app

    model, thresholds = served
    raw = pd.read_csv(io.BytesIO(app.demo_batch_csv()))
    result = app.score_batch(raw, model, None, "Logistic Regression", thresholds)
    assert len(result) == len(raw)
    assert set(result["Final_Tier"]) <= {"High Risk", "Caution", "Low Risk"}
    assert result["Final_Tier"].iloc[0] == "High Risk"  # sorted riskiest first


def _click(at: AppTest, label: str) -> AppTest:
    next(b for b in at.button if b.label == label).click()
    return at.run(timeout=60)


def test_app_renders_without_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert len(at.tabs) >= 3


def test_indonesian_scam_preset_is_escalated_by_rules():
    at = _click(AppTest.from_file(APP, default_timeout=60).run(), "🚩 Indonesian scam, faked logo")
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "High Risk" in html
    assert "escalated" in html


def test_deep_link_opens_an_analysed_example():
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["example"] = "scam"
    at.run()
    assert not at.exception
    assert "High Risk" in " ".join(m.value for m in at.markdown)


def test_normal_preset_is_low_risk():
    at = _click(AppTest.from_file(APP, default_timeout=60).run(), "🟢 Normal job")
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Low Risk" in html
