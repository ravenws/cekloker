"""Evaluate the hybrid detector (served ML model + bilingual scam rules).

Same group-aware test split as everything else. The rules were written from
public scam advisories, not fitted to EMSCAD; this script measures what they
cost (extra false positives on legitimate postings) and what they buy
(scams caught, resistance to faked metadata, Indonesian coverage).

Outputs:
  outputs/rule_hits.csv              how often each rule fires on legit vs scam test postings
  outputs/hybrid_vs_ml.csv           ML-only vs hybrid at the High-Risk and Caution levels
  outputs/hybrid_fairness.csv        High-Risk false positive rate by SME-style subgroup, hybrid
  outputs/hybrid_robustness.csv      metadata-evasion attack, ML-only vs hybrid
  outputs/challenge_set_results.csv  hand-written ID/EN postings (illustrative only)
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

from robustness_check import ATTACKS  # noqa: E402
from src.challenge_set import CHALLENGE_SET  # noqa: E402
from src.core import build_features, get_risk_tier, group_train_test_split, sme_fairness_audit  # noqa: E402
from src.scam_rules import RULES, TIER_ORDER, hybrid_assess, scan_text  # noqa: E402
from train_classical import MODELS_DIR, OUTPUTS_DIR, load_clean  # noqa: E402


def tiers_from_scores(scores, thresholds) -> list[str]:
    return [get_risk_tier(float(s), thresholds) for s in scores]


def at_least(tiers, level: str) -> np.ndarray:
    return np.array([TIER_ORDER.index(t) >= TIER_ORDER.index(level) for t in tiers])


def operating_point(name: str, y: np.ndarray, tiers, level: str) -> dict:
    pred = at_least(tiers, level)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "System": name,
        "Flag_Level": f"{level} or above",
        "Scams_Caught": tp,
        "Scam_Recall": round(recall, 4),
        "Precision": round(precision, 4),
        "F1": round(f1, 4),
        "Legit_Flagged": fp,
        "Legit_FPR": round(fp / int((y == 0).sum()), 4),
    }


def rule_hit_table(test_df: pd.DataFrame) -> pd.DataFrame:
    y = test_df["fraudulent"].values
    hits = [{h.rule_id for h in scan_text(t)} for t in test_df["combined_text"]]
    rows = []
    for rule in RULES:
        fired = np.array([rule.rule_id in h for h in hits])
        rows.append(
            {
                "Rule": rule.rule_id,
                "Severity": rule.severity,
                "Fires_On_Scams": int((fired & (y == 1)).sum()),
                "Scam_Hit_Rate": round(float(fired[y == 1].mean()), 4),
                "Fires_On_Legit": int((fired & (y == 0)).sum()),
                "Legit_Hit_Rate": round(float(fired[y == 0].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def robustness(model, thresholds, test_df: pd.DataFrame) -> pd.DataFrame:
    scams = test_df[test_df["fraudulent"] == 1].reset_index(drop=True)
    base_tiers = tiers_from_scores(model.predict_proba(scams)[:, 1], thresholds)
    base_hybrid = hybrid_assess(scams["combined_text"], base_tiers)["Final_Tier"].tolist()
    rows = []
    for system, base in [("ML only", base_tiers), ("Hybrid (ML + rules)", base_hybrid)]:
        flagged = scams[np.array(base) == "High Risk"].reset_index(drop=True)
        for attack, edits in ATTACKS.items():
            edited = flagged.copy()
            for col, val in edits.items():
                edited[col] = val
            edited = build_features(edited)
            tiers = tiers_from_scores(model.predict_proba(edited)[:, 1], thresholds)
            if system.startswith("Hybrid"):
                tiers = hybrid_assess(edited["combined_text"], tiers)["Final_Tier"].tolist()
            tiers = np.array(tiers)
            rows.append(
                {
                    "System": system,
                    "Edit": attack,
                    "Scams_Flagged_High_Risk": len(flagged),
                    "Evasion_Rate_(no_longer_High_Risk)": round(float(np.mean(tiers != "High Risk")), 3),
                    "Fell_to_Low_Risk": round(float(np.mean(tiers == "Low Risk")), 3),
                }
            )
    return pd.DataFrame(rows)


def challenge(model, thresholds) -> pd.DataFrame:
    df = build_features(pd.DataFrame(CHALLENGE_SET))
    scores = model.predict_proba(df)[:, 1]
    ml_tiers = tiers_from_scores(scores, thresholds)
    hybrid = hybrid_assess(df["combined_text"], ml_tiers)
    return pd.DataFrame(
        {
            "Probe (hand-written, illustrative)": df["Probe"],
            "Expected": df["Expected"],
            "ML_Score": np.round(scores, 3),
            "ML_Tier": ml_tiers,
            "Rules_Triggered": hybrid["Rules_Triggered"],
            "Hybrid_Tier": hybrid["Final_Tier"],
        }
    )


def main() -> None:
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    thresholds = metadata["risk_thresholds"][metadata["served_model"]]
    model = joblib.load(MODELS_DIR / "served_model.joblib")
    _, test_df = group_train_test_split(load_clean())
    y = test_df["fraudulent"].values

    ml_tiers = tiers_from_scores(model.predict_proba(test_df)[:, 1], thresholds)
    hybrid = hybrid_assess(test_df["combined_text"], ml_tiers)
    hybrid_tiers = hybrid["Final_Tier"].tolist()

    outputs = {
        "rule_hits.csv": rule_hit_table(test_df),
        "hybrid_vs_ml.csv": pd.DataFrame(
            [
                operating_point("ML only", y, ml_tiers, "High Risk"),
                operating_point("Hybrid (ML + rules)", y, hybrid_tiers, "High Risk"),
                operating_point("ML only", y, ml_tiers, "Caution"),
                operating_point("Hybrid (ML + rules)", y, hybrid_tiers, "Caution"),
            ]
        ),
        "hybrid_fairness.csv": sme_fairness_audit(test_df, at_least(hybrid_tiers, "High Risk").astype(float), 0.5),
        "hybrid_robustness.csv": robustness(model, thresholds, test_df),
        "challenge_set_results.csv": challenge(model, thresholds),
    }
    escalated = hybrid["Escalated_By_Rules"].values
    print(
        f"Rules escalated {escalated.sum()} of {len(test_df)} test postings "
        f"({int((escalated & (y == 1)).sum())} scams, {int((escalated & (y == 0)).sum())} legit)."
    )
    for name, frame in outputs.items():
        frame.to_csv(OUTPUTS_DIR / name, index=False)
        print(f"\n== {name}\n{frame.to_string(index=False)}")


if __name__ == "__main__":
    main()
