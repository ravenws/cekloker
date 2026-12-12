# Model Card: CekLoker fake-job-posting detector

This card follows the format of Mitchell et al., *Model Cards for Model Reporting* (2019). Each number comes from a file in `outputs/`.

## Model details
- **System:** hybrid. (1) TF-IDF (1–2 grams, 15k features, English stop words, sublinear TF), 6 binary metadata features and 3 one-hot categorical features feed a **Logistic Regression** (`C = 8`, `class_weight="balanced"`). (2) 10 hand-written bilingual (Indonesian/English) scam-pattern rules can raise the model's tier and cannot lower it.
- **Output:** an uncalibrated risk score in [0, 1], mapped to three tiers: Low Risk (< 0.058), Caution (≥ 0.058) and High Risk (≥ 0.711). Final tier = max(model tier, rule floor).
- **Artefact:** `models/served_model.joblib` (scikit-learn 1.9.1 pipeline), with thresholds in `models/metadata.json`.
- **License:** Apache 2.0.

## Intended use
- **Primary users:** job seekers checking a posting before they apply, and campus Career Development Centre (CDC) or job-board moderators triaging submissions.
- **Intended use:** early-warning triage. A person reviews each flagged posting before acting.
- **Out of scope:** rejecting, banning or reporting employers without review; decisions about a person; treating a Low tier as proof of safety.

## Training data
- **EMSCAD** (Employment Scam Aegean Dataset, CC0, via Kaggle): 17,880 English postings, mostly from the US, 2012–2014. We dropped 2,164 exact duplicates, leaving 15,716 postings, 707 scams (4.5%) and 4,610 posting groups.
- The dataset authors masked emails, phone numbers and URLs.

## Evaluation protocol
- Group-aware 80/20 split (`StratifiedGroupKFold`). Postings sharing a normalised company profile, or a description when the profile is empty, form one group, and each group sits on one side of the split.
- We ran 5-fold group cross-validation on the train set to choose the model and thresholds from out-of-fold predictions, then scored the test set (3,144 postings, 142 scams).
- `outputs/protocol_ablation.csv` shows that a random split with duplicates raises the same model's PR-AUC from 0.663 to 0.950.

## Metrics (test set)
| Metric | ML only | Hybrid |
|---|---|---|
| PR-AUC | 0.663 | n/a (rules produce no score) |
| ROC-AUC | 0.932 | n/a |
| High-Risk precision / recall | 0.752 / 0.578 | 0.739 / 0.578 |
| High-Risk false-positive rate (legit) | 0.90% | 0.97% |
| Scams at Caution or above | 93.7% | 93.7% |
| Legit postings at Caution or above | 29.2% | 29.3% |

## Fairness considerations
High-Risk false-positive rate on legitimate postings, with 95% Wilson intervals: all postings 0.9% (0.6–1.3%); no company logo 5.9% (4.0–8.5%); short postings 5.7% (1.9–15.4%); SME-style proxy (short, no logo, no salary) 6.5% (1.8–20.7%, n = 31). The model flags small and informal employers more often. The UI describes Caution as “common in scams and in small SMEs” and asks the user to verify the company.

WhatsApp contact counts as a *warning* rule and cannot escalate a posting alone, because many legitimate Indonesian SMEs recruit over WhatsApp.

## Robustness
We took the 82 test scams flagged High Risk and faked a logo, screening questions and a generic profile. 76% fell below High Risk and 4.9% reached Low. The rule layer leaves this result unchanged on EMSCAD: none of those scams triggers a critical rule.

## Known limitations
- The model has seen no Indonesian and no post-2014 scams. We checked the rule layer on 12 postings we wrote ourselves; they show the gap and cannot estimate accuracy.
- The model learns employer names, such as “aptitude staffing”, that carry no signal for new employers.
- The scores are uncalibrated.

## Ethical considerations & privacy
- The app stores no input and calls no external service.
- Batch CSV exports neutralise spreadsheet formula injection.
- Before a real deployment: label a sample of Indonesian postings with a CDC partner, re-measure fairness on it, and give wrongly flagged employers a way to appeal.
