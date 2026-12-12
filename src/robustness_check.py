"""Metadata-evasion test: can a scammer escape High Risk by faking cheap metadata?

The hybrid (ML + rules) version of this test, plus the Indonesian/English
challenge set, lives in evaluate_hybrid.py.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

from src.core import build_features, group_train_test_split  # noqa: E402
from train_classical import MODELS_DIR, OUTPUTS_DIR, load_clean  # noqa: E402

GENERIC_PROFILE = "We are a growing company dedicated to helping our clients and employees succeed."

ATTACKS = {
    "Add company logo": {"has_company_logo": 1},
    "Add logo + screening questions": {"has_company_logo": 1, "has_questions": 1},
    "Add generic company profile": {"company_profile": GENERIC_PROFILE},
    "All of the above": {"has_company_logo": 1, "has_questions": 1, "company_profile": GENERIC_PROFILE},
}


def metadata_evasion(model, thresholds: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    scams = test_df[test_df["fraudulent"] == 1].copy()
    base = model.predict_proba(scams)[:, 1]
    flagged = scams[base >= thresholds["high"]].reset_index(drop=True)
    base_flagged = base[base >= thresholds["high"]]
    rows = []
    for name, edits in ATTACKS.items():
        edited = flagged.copy()
        for col, val in edits.items():
            edited[col] = val
        edited = build_features(edited)
        new = model.predict_proba(edited)[:, 1]
        rows.append(
            {
                "Edit": name,
                "Scams_Flagged_High_Risk": len(flagged),
                "Evasion_Rate_(no_longer_High_Risk)": round(float(np.mean(new < thresholds["high"])), 3),
                "Fell_to_Low_Risk": round(float(np.mean(new < thresholds["caution"])), 3),
                "Median_Score_Before": round(float(np.median(base_flagged)), 3),
                "Median_Score_After": round(float(np.median(new)), 3),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    thresholds = metadata["risk_thresholds"][metadata["served_model"]]
    model = joblib.load(MODELS_DIR / "served_model.joblib")
    _, test_df = group_train_test_split(load_clean())

    evasion = metadata_evasion(model, thresholds, test_df)
    evasion.to_csv(OUTPUTS_DIR / "robustness_report.csv", index=False)
    print(evasion.to_string(index=False))


if __name__ == "__main__":
    main()
