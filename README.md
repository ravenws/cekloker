<div align="center">

# 🛡️ CekLoker: Job-Scam Early Warning for Indonesian Job Seekers

**An explainable ML model plus bilingual (Indonesian/English) scam rules, evaluated on a leakage-free split and audited for fairness and evasion.**

<!-- After deploying (see "Deploy in 5 minutes"), uncomment and replace YOUR-APP / YOUR-USER:
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app/?example=id-scam)
[![CI](https://github.com/YOUR-USER/cekloker/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR-USER/cekloker/actions/workflows/ci.yml)
-->
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-Apache_2.0-blue)

<img src="docs/assets/demo-id-scam.png" width="860" alt="An Indonesian task scam with a faked logo: the ML model alone says Low Risk, the scam rules escalate it to High Risk and highlight the evidence">

<sub>An Indonesian “like & share” task scam with a <b>faked logo and company profile</b>. The ML model scores it Low Risk (2.2/100). The rule layer finds the fee, bank-account and KTP requests and raises it to High Risk.</sub>

</div>

---

## The problem

Scammers use fake job postings to collect “registration fees”, KTP photos and bank details from fresh graduates. CekLoker gives you, or a campus **Career Development Centre (CDC)** moderator, a risk tier, the evidence behind it and a safety checklist before you pay or send a document. The project targets **SDG 8: Decent Work and Economic Growth**.

## Highlights

| | |
|---|---|
| 🔍 **Leakage found and fixed** | EMSCAD contains 2,164 exact duplicates and many repeated employers. On a random split our Logistic Regression reaches **PR-AUC 0.95**. On a duplicate-free split grouped by employer, the same model scores **0.66**. All results below use the grouped split. |
| 🧠 **Explanations from the model itself** | We serve Logistic Regression, so the red and green phrases in the app are its per-word contributions to the score. |
| 🇮🇩 **Rule layer for a documented blind spot** | We trained the model on English US postings from 2012–2014, and it misses Indonesian scams once the scammer fakes a logo. Our 10 bilingual scam-payload rules add **2 false positives among 3,002** legitimate test postings and catch no extra EMSCAD scams. On 12 Indonesian/English postings we wrote alongside the rules, they lift 5 of 6 scams to High Risk. The model alone lifts none. Treat that set as a regression test with 12 examples. |
| ⚖️ **Fairness audit** | We report the High-Risk false-positive rate per SME-style subgroup with 95% Wilson intervals. The model flags postings without a logo about 6× more often than average. |
| 🥷 **Evasion test** | A scammer who adds a logo, screening questions and a generic profile pushes **76%** of caught scams below High Risk. The app tells users to verify the company even at Low Risk. |
| 📦 **Batch triage** | Moderators upload a CSV and download a list sorted by risk. The export neutralises spreadsheet formula injection. |
| ✅ **Engineering** | Unit and end-to-end Streamlit tests, GitHub Actions CI and pinned dependencies. Re-running `train_classical.py` reproduces the four classical models' metrics to the fourth decimal. |

Deep links open an analysed example: `?example=id-scam`, `?example=scam`, `?example=sme`, `?example=normal`.

---

## Architecture

```mermaid
flowchart LR
    P["Job posting<br/>(text + metadata)"] --> F["TF-IDF 1–2 grams<br/>+ metadata + categories"]
    F --> M["Logistic Regression<br/>(served model)"]
    M --> T{"ML tier<br/>Low / Caution / High"}
    P --> R["10 bilingual scam rules<br/>(ID + EN, negation-aware)"]
    R --> FL{"Rule floor<br/>1 critical → High<br/>2 warnings → Caution"}
    T --> V["Final tier = max(ML, rules)"]
    FL --> V
    V --> O["Verdict · highlighted evidence<br/>· safety checklist"]
```

* **ML model.** TF-IDF (1–2 grams, 15k features), six metadata flags (logo, salary, screening questions, remote, short posting, company profile) and three categories (employment type, experience, education).
* **Risk tiers.** We picked both cut-offs on out-of-fold predictions. *High Risk* starts at the max-F1 threshold (score ≥ 71.1). *Caution* starts at the score that still catches 85% of scams (≥ 5.8). The score ranks postings; we did not calibrate it as a probability.
* **Scam rules** ([`src/scam_rules.py`](src/scam_rules.py)) look for the request a scam has to make in the end: upfront fees (`biaya pendaftaran`, “refundable admin fee”), bank or OTP details (`nomor rekening`, `kode OTP`), like-and-share tasks and fake cheques. One of these *critical* rules raises the posting to High Risk. Legitimate SMEs also use WhatsApp, urgency and “no experience needed”, so those count as *warnings*, and a posting needs two to reach Caution. The rules skip negated mentions such as “tidak dipungut biaya” or “we never charge an application fee”. Rules can raise a tier and cannot lower one.

---

## Results

### 1 · Evaluation protocol

We removed duplicates, then split 80/20 by group: postings sharing a company profile (or, without one, a description) stay on the same side. We chose models and thresholds with 5-fold group cross-validation on the train set and scored the test set at the end.

| Protocol (same Logistic Regression) | PR-AUC | ROC-AUC | Fraud F1 @ 0.5 |
|---|---|---|---|
| With duplicates, random split (typical notebook) | 0.950 | 0.995 | 0.860 |
| Duplicates removed, random split | 0.886 | 0.989 | 0.785 |
| **Duplicates removed, group split (this project)** | **0.663** | **0.932** | **0.613** |

A random split lets the model memorise employers: “aptitude staffing” appears in 61 postings, all scams.

### 2 · Model comparison (test set: 3,144 postings, 142 scams)

| Model | CV PR-AUC (mean ± std) | Threshold | Precision | Recall | F1 | Balanced Acc. | PR-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic Regression (served)** | 0.682 ± 0.107 | 0.711 | 0.752 | 0.578 | 0.653 | 0.784 | 0.663 |
| LightGBM | 0.678 ± 0.080 | 0.172 | 0.698 | 0.585 | 0.636 | 0.786 | 0.673 |
| Random Forest | 0.624 ± 0.100 | 0.445 | 0.667 | 0.423 | 0.517 | 0.706 | 0.636 |
| Multinomial NB | 0.540 ± 0.145 | 0.046 | 0.158 | 0.662 | 0.254 | 0.747 | 0.411 |
| DistilBERT (fine-tuned, GPU) | n/a | 0.984 | 0.907 | 0.345 | 0.500 | 0.672 | 0.652 |

**Served model.** Logistic Regression has the best cross-validated PR-AUC, and its weights explain its own scores. An earlier version scored with LightGBM and explained with LR, so the explanation could contradict the score. We kept `C = 8` over `C = 16`: their 0.006 CV gap sits far inside the fold-to-fold std of about 0.11. About 95% of postings are legitimate, so we ignored accuracy when choosing.

**Tiers on the test set.** The app puts 57.7% of scams in High Risk and 35.9% in Caution, 93.7% in total. The cost: 28.3% of legitimate postings get a Caution label and 0.9% get High Risk. We judged a missed scam costlier than an extra caution for an early-warning tool ([trade-off table](outputs/tier_tradeoff.csv)).

### 3 · Rule layer: cost and benefit ([`src/evaluate_hybrid.py`](src/evaluate_hybrid.py))

| EMSCAD test set | Scams caught (High Risk) | Precision | Legit flagged High Risk | Legit FPR |
|---|---|---|---|---|
| ML only | 82 / 142 | 0.752 | 27 / 3,002 | 0.90% |
| Hybrid (ML + rules) | 82 / 142 | 0.739 | 29 / 3,002 | 0.97% |

| Challenge set (12 postings we wrote) | ML only | Hybrid |
|---|---|---|
| Modern or Indonesian **scams** at High Risk | 0 / 6 | **5 / 6** (the 6th at Caution) |
| **Legitimate** postings escalated by rules | n/a | 0 / 6 |

**Reading these numbers.**
* No critical rule fires on any of the 142 EMSCAD test scams. Those 2012–2014 scams seldom state the payment request, and EMSCAD masks emails, phone numbers and URLs. On EMSCAD the rules cost 2 false positives and gain nothing.
* The rules target scams EMSCAD lacks: Indonesian text, task scams and fees for a “medical check-up”. The ML model misses these, most of all once the metadata looks legitimate. We wrote the 12 challenge postings ourselves, so they show the gap and guard against regressions. They do not measure accuracy.
* We wrote the rules from public scam advisories. After a first test-set run we narrowed them using train-split evidence: “mystery shopper” and the company name “MoneyGram” had fired on legitimate train postings. A second test run produced identical numbers.

### 4 · Responsible AI

**False positives on SME-style postings** (High-Risk threshold, [`outputs/fairness_report.csv`](outputs/fairness_report.csv)):

| Subgroup (legitimate postings) | n | FPR | 95% CI |
|---|---|---|---|
| All | 3,002 | 0.9% | 0.6%–1.3% |
| No company logo | 443 | 5.9% | 4.0%–8.5% |
| SME-style proxy (short + no logo + no salary) | 31 | 6.5% | 1.8%–20.7% |

EMSCAD has no company-size label, so “SME-style” is a proxy, and n = 31 gives a wide interval.

**Evasion** ([`outputs/hybrid_robustness.csv`](outputs/hybrid_robustness.csv)). We took the 82 test scams flagged High Risk and added a logo, screening questions and a one-line generic profile. 76% dropped below High Risk: most to Caution, 4.9% to Low. Scammers can fake metadata for free, so the rule layer reads the payment and data requests in the text.

**Governance.** CekLoker flags postings for a person to review. Moderators should check each flagged posting before acting, and the tool bans no one. The app stores no input and calls no external API. Private deployments can set `APP_PASSWORD` to enable a password gate with per-IP rate limiting.

Details in the [Model Card](docs/MODEL_CARD.md).

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py                 # → http://localhost:8501/?example=id-scam
```

Tests (unit, plus end-to-end app tests with Streamlit's `AppTest`):

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

### Deploy in 5 minutes (Streamlit Community Cloud, free)

1. Push this repo to GitHub. The model file is about 750 KB, so it lives in the repo.
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → pick the repo, branch `main`, file `app.py`, and **Python 3.12** under *Advanced settings*.
3. Paste the app URL into the badges at the top of this README and uncomment them. Put `…/?example=id-scam` on your CV.

### Reproduce training

Download **Recruitment Scam / EMSCAD** (CC0) from [Kaggle](https://www.kaggle.com/datasets/amruthjithrajvr/recruitment-scam) and put `DataSet.csv` in the project root. Git ignores it. Then run:

```bash
pip install -r requirements-train.txt
python src/eda.py                 # clean HTML, engineer features, drop duplicates
python src/tune_logreg.py         # optional: C grid search with group CV (~3 min)
python src/train_classical.py     # group CV, thresholds, served model, fairness audit (~3 min)
python src/protocol_ablation.py   # optional: leakage ablation table
python src/robustness_check.py    # metadata-evasion attack on the ML model
python src/evaluate_hybrid.py     # rule layer: cost on EMSCAD, robustness, challenge set
```

<details>
<summary><b>Optional: DistilBERT</b> (GPU recommended)</summary>

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build for your GPU
pip install transformers
python src/train_distilbert.py              # fine-tune + add a row to model_comparison.csv
python src/train_distilbert.py --eval-only  # rescore a saved model
```
DistilBERT uses the same group split and takes its thresholds from a group-aware 10% validation slice of the train set. Git ignores the weights in `models/distilbert/`, and the app offers DistilBERT once they exist.
</details>

---

## Limitations & future work

* **Language and time shift.** The ML model has seen no Indonesian and no post-2014 scams. The rule layer narrows the gap, but nobody has tested it on real, labelled Indonesian postings yet. Next step: label Indonesian postings with a CDC partner, then fine-tune a multilingual model such as IndoBERT under the same group protocol.
* **Memorised names.** The model still weights employer names from training, such as “aptitude staffing”, which carry no signal for new employers.
* **Uncalibrated scores.** Thresholds define the tiers. Calibration would let you read the score as a probability.
* **Small subgroups.** The SME-style fairness estimates have wide confidence intervals.

---

## Project structure

```text
├── app.py                      # Streamlit app: analyze · batch screening · performance & ethics
├── src/
│   ├── core.py                 # Shared features, leakage-free split, thresholds, metrics, explanations
│   ├── scam_rules.py           # 10 bilingual scam-pattern rules + hybrid escalation policy
│   ├── highlight.py            # XSS-safe evidence highlighting
│   ├── challenge_set.py        # 12 hand-written ID/EN postings (illustrative)
│   ├── eda.py                  # HTML cleaning, feature engineering, de-duplication
│   ├── train_classical.py      # Group CV, model comparison, thresholds, served model, fairness
│   ├── tune_logreg.py          # C search with group CV (train only)
│   ├── protocol_ablation.py    # Leakage ablation
│   ├── robustness_check.py     # Metadata-evasion attack on the ML model
│   ├── evaluate_hybrid.py      # Rule-layer evaluation
│   └── train_distilbert.py     # Optional transformer baseline
├── models/                     # served_model.joblib + metadata.json (thresholds, split info)
├── outputs/                    # Source of the tables and charts in this README
├── tests/                      # pytest: core logic, rules, highlighting, end-to-end app
├── docs/MODEL_CARD.md
└── .github/workflows/ci.yml    # Lint + tests on each push
```

<!--
## Team
Built as a team final project for an undergraduate Artificial Intelligence course.
- **Your Name**: (what YOU built, e.g. leakage-free evaluation protocol, hybrid rule layer, Streamlit app)
- Teammate: ...
-->

## 🇮🇩 Ringkasan

CekLoker menilai risiko lowongan kerja dengan dua lapis: model ML yang bisa menjelaskan skornya, dan aturan pola penipuan dwibahasa yang mencari permintaan biaya pendaftaran, nomor rekening, OTP, KTP, tugas *like & share*, serta cek palsu. Kami menghapus duplikat dan membagi data per perusahaan agar model tidak menghafal pemberi kerja. Kami juga mengukur *false positive* pada lowongan bergaya UMKM dan menguji apakah logo palsu bisa mengelabui model. Hasilnya berupa peringatan dini untuk ditinjau manusia; CekLoker tidak memblokir siapa pun.

**Dataset:** EMSCAD (CC0), 17,880 postings, 15,716 after removing exact duplicates. **License:** Apache 2.0.
