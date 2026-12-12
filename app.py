"""CekLoker: hybrid job-scam early-warning app (Streamlit). Rename via APP_NAME below.

Tab 1  Analyze one posting: hybrid verdict, highlighted evidence, rule hits, model reasons.
Tab 2  Batch screening for Career Development Centre (CDC) moderators: CSV in, triage CSV out.
Tab 3  Model performance, leakage-free evaluation, fairness and robustness audits.
"""

import hmac
import html
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.challenge_set import CHALLENGE_SET  # noqa: E402
from src.core import (  # noqa: E402
    CAT_COLS,
    CAT_OPTIONS,
    CAUTION_RECALL,
    META_FLAGS,
    TEXT_FIELDS,
    build_features,
    explain_linear_text,
    format_job_input,
    get_risk_tier,
)
from src.highlight import Highlight, phrase_highlights, render_html  # noqa: E402
from src.scam_rules import CRITICAL, combine_tiers, hybrid_assess, scan_text  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DISTILBERT_LABEL = "DistilBERT"
TIER_ICONS = {"High Risk": "🔴", "Caution": "🟠", "Low Risk": "🟢"}
TIER_COLORS = {"High Risk": "#f88389", "Caution": "#f8b17f", "Low Risk": "#a7d5ae"}
CAT_LABELS = {
    "employment_type": "Employment type",
    "required_experience": "Required experience",
    "required_education": "Required education",
}
BATCH_MAX_ROWS = 5000
APP_NAME = "CekLoker"

st.set_page_config(page_title=f"{APP_NAME} · Job Scam Early Warning", page_icon="🛡️", layout="wide")


def _challenge_preset(probe_name: str, **cats) -> dict:
    row = next(r for r in CHALLENGE_SET if r["Probe"] == probe_name)
    preset = {k: row[k] for k in TEXT_FIELDS}
    preset.update({k: bool(row[k]) for k in META_FLAGS})
    preset.update({c: cats.get(c, "Unknown") for c in CAT_COLS})
    return preset


PRESETS = {
    "Normal Job": {
        "title": "Junior Data Analyst",
        "company_profile": (
            "PT Nusantara Analytics is a mid-sized fintech and retail analytics firm "
            "headquartered in Jakarta with 120 employees, serving banking and e-commerce clients."
        ),
        "description": (
            "We are looking for a Junior Data Analyst to join our Business Intelligence team. "
            "You will build SQL queries, maintain weekly Looker/Tableau dashboards, and collaborate "
            "with product managers to track customer retention metrics."
        ),
        "requirements": (
            "Bachelor's degree in Statistics, Computer Science, or related field. "
            "1+ year experience with SQL and Python (pandas). Strong communication skills."
        ),
        "has_company_logo": True,
        "telecommuting": False,
        "has_salary": True,
        "has_questions": True,
        "employment_type": "Full-time",
        "required_experience": "Entry level",
        "required_education": "Bachelor's Degree",
    },
    "Scam Job": {
        "title": "Urgent!! Data Entry Clerk - Earn $3,500/Week Working From Home",
        "company_profile": "",
        "description": (
            "Immediate start! No experience needed! Work from home 1-2 hours a day doing simple "
            "copy-paste data entry and earn $800-$3,500 weekly guaranteed! Send your full name, "
            "ID card photo, and bank account details to our HR recruiter on Telegram or Gmail "
            "to receive your starter equipment check and pay a small $45 refundable admin fee."
        ),
        "requirements": "Must have smartphone or laptop, internet connection, and bank account. Start today!",
        "has_company_logo": False,
        "telecommuting": True,
        "has_salary": True,
        "has_questions": False,
        "employment_type": "Part-time",
        "required_experience": "Unknown",
        "required_education": "Unknown",
    },
    "Short SME Job": {
        "title": "Admin & Social Media Staff",
        "company_profile": "Kopi Lokal Roastery - specialty coffee shop & online store in Bandung.",
        "description": (
            "Looking for a friendly admin & social media staff to manage daily Shopee/Tokopedia "
            "orders, reply to customer chats, and post Instagram Reels 3x a week."
        ),
        "requirements": "SMA/SMK or D3, familiar with Instagram & Excel, honest and willing to learn.",
        "has_company_logo": False,
        "telecommuting": False,
        "has_salary": False,
        "has_questions": False,
        "employment_type": "Full-time",
        "required_experience": "Entry level",
        "required_education": "High School or equivalent",
    },
    "ID Task Scam (faked logo)": _challenge_preset(
        "Same ID task scam + faked logo & profile", employment_type="Part-time"
    ),
}
PRESET_BUTTONS = [
    ("🟢 Normal job", "Normal Job"),
    ("🔴 Classic scam", "Scam Job"),
    ("🏪 Small SME", "Short SME Job"),
    ("🚩 Indonesian scam, faked logo", "ID Task Scam (faked logo)"),
]
# Shareable deep links, e.g. https://<your-app>.streamlit.app/?example=id-scam
EXAMPLE_LINKS = {
    "normal": "Normal Job",
    "scam": "Scam Job",
    "sme": "Short SME Job",
    "id-scam": "ID Task Scam (faked logo)",
}
INPUT_KEYS = list(PRESETS["Normal Job"].keys())


# ----------------------------------------------------------------------------- model


@st.cache_resource
def load_artifacts():
    metadata = json.loads((MODELS_DIR / "metadata.json").read_text())
    served = joblib.load(MODELS_DIR / "served_model.joblib")

    distilbert_bundle = None
    distilbert_dir = MODELS_DIR / "distilbert"
    if metadata.get("distilbert_available") and distilbert_dir.exists():
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            pass
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(distilbert_dir)
            model = AutoModelForSequenceClassification.from_pretrained(distilbert_dir).to(device)
            model.eval()
            distilbert_bundle = (model, tokenizer, device)
    return metadata, served, distilbert_bundle


def predict_scores(df: pd.DataFrame, served, distilbert_bundle, model_name: str) -> np.ndarray:
    if model_name != DISTILBERT_LABEL or distilbert_bundle is None:
        return served.predict_proba(df)[:, 1]

    import torch

    model, tokenizer, device = distilbert_bundle
    texts = format_job_input(df)
    scores = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i : i + 32], truncation=True, padding=True, max_length=256, return_tensors="pt").to(
                device
            )
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(**enc).logits
            scores.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


def compute_metadata_influence(base_row: dict, base_score: float, served, distilbert_bundle, model_name: str):
    """How much flipping each metadata toggle (one at a time) changes the risk score."""
    toggles = [
        ("has_company_logo", "Has company logo"),
        ("telecommuting", "WFH / remote"),
        ("has_salary", "Salary listed"),
        ("has_questions", "Screening questions"),
    ]
    rows = []
    for col, label in toggles:
        flipped = dict(base_row)
        flipped[col] = 1 - int(base_row[col])
        flipped_score = float(
            predict_scores(build_features(pd.DataFrame([flipped])), served, distilbert_bundle, model_name)[0]
        )
        rows.append(
            {
                "Metadata": label,
                "Current value": "Yes" if int(base_row[col]) == 1 else "No",
                "Risk impact (pts)": round((base_score - flipped_score) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def apply_preset(preset_name: str) -> None:
    for key, value in PRESETS[preset_name].items():
        st.session_state[key] = value


# ----------------------------------------------------------------------------- optional password gate

SENSITIVE_SESSION_KEYS = ("authenticated", "has_run_once", *INPUT_KEYS)


class AuthRateLimiter:
    """In-memory cooldown limiter for failed password attempts (one per client)."""

    def __init__(self, max_attempts: int = 5, lockout_seconds: float = 60.0):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self._failures = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()

    def _clear_expired_lockout(self, now: float) -> None:
        if self._locked_until > 0.0 and now >= self._locked_until:
            self._failures = 0
            self._locked_until = 0.0

    def remaining_lockout_seconds(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            return max(0.0, self._locked_until - current)

    def record_failure(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        with self._lock:
            self._clear_expired_lockout(current)
            self._failures += 1
            if self._failures >= self.max_attempts:
                self._locked_until = current + self.lockout_seconds
            return max(0.0, self._locked_until - current)

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._locked_until = 0.0


@st.cache_resource
def _limiter_registry() -> tuple[dict, threading.Lock]:
    return {}, threading.Lock()


def get_auth_rate_limiter() -> AuthRateLimiter:
    """One limiter per client IP, so one person's wrong guesses don't lock out everyone."""
    try:
        client_key = st.context.ip_address or "shared"
    except AttributeError:
        client_key = "shared"
    registry, lock = _limiter_registry()
    with lock:
        return registry.setdefault(client_key, AuthRateLimiter())


def verify_password(entered: str, expected: str) -> bool:
    """Constant-time comparison for app password verification."""
    if not entered or not expected:
        return False
    return hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8"))


def get_configured_password() -> str | None:
    """Read the app password from APP_PASSWORD env var or .streamlit/secrets.toml."""
    env_pw = os.environ.get("APP_PASSWORD")
    if env_pw:
        return env_pw
    try:
        secret_pw = st.secrets.get("app_password")
    except (FileNotFoundError, KeyError, st.errors.StreamlitSecretNotFoundError):
        return None
    return str(secret_pw) if secret_pw else None


def logout_user() -> None:
    for key in SENSITIVE_SESSION_KEYS:
        st.session_state.pop(key, None)


def require_authentication() -> None:
    """Optional password gate, active only when a password is configured."""
    configured_pw = get_configured_password()
    if not configured_pw or st.session_state.get("authenticated", False):
        return

    st.title("Authentication Required")
    limiter = get_auth_rate_limiter()
    remaining = limiter.remaining_lockout_seconds()
    if remaining > 0:
        st.error(f"Too many failed attempts. Please wait {math.ceil(remaining)}s and try again.")
        st.stop()

    with st.form("login_form"):
        entered_pw = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Unlock", type="primary")

    if submitted:
        if verify_password(entered_pw, configured_pw):
            limiter.record_success()
            st.session_state["authenticated"] = True
            st.session_state.pop("login_password", None)
            st.rerun()
        else:
            lockout = limiter.record_failure()
            st.error(
                f"Incorrect password. Locked out for {math.ceil(lockout)}s." if lockout > 0 else "Incorrect password."
            )
    st.stop()


# ----------------------------------------------------------------------------- small HTML components


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def verdict_card_html(final_tier: str, ml_tier: str, score: float, escalated: bool, n_rules: int) -> str:
    color = TIER_COLORS[final_tier]
    if escalated:
        detail = (
            f"The ML model alone said <b>{ml_tier}</b> (score {score * 100:.1f}/100). "
            f"<b>{n_rules} scam-pattern rule(s)</b> escalated it; the evidence is highlighted below."
        )
    elif n_rules:
        detail = f"ML score {score * 100:.1f}/100. {n_rules} scam-pattern rule(s) also fired."
    else:
        detail = f"ML score {score * 100:.1f}/100. No scam-pattern rules fired."
    advice = {
        "High Risk": "Strong scam indicators. Do not pay anything or share documents; verify the company first.",
        "Caution": "Some risk signals or missing company details, common in scams and in small SMEs. Verify first.",
        "Low Risk": "No strong scam signals found. Verify the company and recruiter before you apply.",
    }[final_tier]
    return f"""
<div style="border:1px solid {color};border-left:8px solid {color};padding:16px 20px;background:#262930;">
  <div style="font-size:.75rem;letter-spacing:.12em;color:#8f95a4;">FINAL VERDICT · HYBRID (ML MODEL + SCAM RULES)</div>
  <div style="font-size:2.1rem;font-weight:700;color:{color};line-height:1.25;">{TIER_ICONS[final_tier]} {final_tier}</div>
  <div style="color:#d3dae6;margin-top:4px;">{advice}</div>
  <div style="color:#b2bbca;font-size:.9rem;margin-top:8px;">{detail}</div>
</div>"""


def score_bar_html(score: float, thresholds: dict) -> str:
    c, h = thresholds["caution"] * 100, thresholds["high"] * 100
    s = min(max(score * 100, 0.0), 100.0)
    return f"""
<div style="margin:14px 0 26px 0;">
  <div style="font-size:.8rem;color:#8f95a4;margin-bottom:4px;">ML risk score {s:.1f} / 100, with the tier bands it falls into</div>
  <div style="position:relative;height:16px;display:flex;border:1px solid #414650;">
    <div style="width:{c}%;background:rgba(167,213,174,.35);"></div>
    <div style="width:{h - c}%;background:rgba(248,177,127,.30);"></div>
    <div style="width:{100 - h}%;background:rgba(248,131,137,.35);"></div>
    <div style="position:absolute;left:calc({s}% - 2px);top:-5px;width:4px;height:24px;background:#d3dae6;"></div>
    <div style="position:absolute;left:{c}%;top:20px;font-size:.72rem;color:#f8b17f;white-space:nowrap;">▲ Caution ≥ {c:.1f}</div>
    <div style="position:absolute;left:{h}%;top:20px;font-size:.72rem;color:#f88389;white-space:nowrap;">▲ High ≥ {h:.1f}</div>
  </div>
</div>"""


def rule_card_html(hit) -> str:
    critical = hit.severity == CRITICAL
    color = "#f88389" if critical else "#f8b17f"
    badge = "CRITICAL" if critical else "WARNING"
    quotes = " · ".join(f"“{html.escape(e)}”" for e in hit.evidence)
    return f"""
<div style="border-left:4px solid {color};background:#262930;padding:10px 14px;margin-bottom:8px;">
  <span style="font-size:.7rem;font-weight:700;letter-spacing:.1em;color:{color};">{badge}</span>
  <span style="font-weight:600;color:#d3dae6;margin-left:8px;">{html.escape(hit.title)}</span>
  <div style="font-family:monospace;font-size:.85rem;color:#94e0e0;margin:4px 0;">{quotes}</div>
  <div style="font-size:.85rem;color:#b2bbca;">{html.escape(hit.why)}</div>
</div>"""


HIGHLIGHT_LEGEND = (
    '<span style="background:rgba(248,131,137,.38);border-bottom:2px solid #f88389;padding:0 4px;">scam rule</span> '
    '<span style="background:rgba(248,177,127,.30);padding:0 4px;">model red flag</span> '
    '<span style="background:rgba(167,213,174,.28);padding:0 4px;">model green flag</span> '
    '<span style="color:#8f95a4;">· hover a highlight for details</span>'
)


# ----------------------------------------------------------------------------- tab 1: single posting


def render_detection_tab(served, distilbert_bundle, model_name: str, thresholds: dict) -> None:
    st.markdown("##### Try an example, or paste a real posting below")
    cols = st.columns(len(PRESET_BUTTONS))
    for col, (label, preset) in zip(cols, PRESET_BUTTONS, strict=False):
        if col.button(label, width="stretch"):
            apply_preset(preset)
            st.session_state["has_run_once"] = True
    if "title" not in st.session_state:
        linked = EXAMPLE_LINKS.get(st.query_params.get("example", ""))
        apply_preset(linked or "Normal Job")
        if linked:
            st.session_state["has_run_once"] = True

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.text_input("Job title", key="title")
        st.text_area("Company profile", key="company_profile", height=80)
        st.text_area("Job description", key="description", height=140)
        st.text_area("Requirements", key="requirements", height=80)
    with col_right:
        st.markdown("**Posting metadata**")
        st.checkbox("Has company logo?", key="has_company_logo")
        st.checkbox("WFH / remote (telecommuting)?", key="telecommuting")
        st.checkbox("Salary listed?", key="has_salary")
        st.checkbox("Screening questions included?", key="has_questions")
        for col in CAT_COLS:
            st.selectbox(CAT_LABELS[col], CAT_OPTIONS[col], key=col)
        st.caption("Leave a field on *Unknown* if the posting doesn't say. Works with English and Indonesian text.")
        analyze_btn = st.button("Analyze job posting", type="primary", width="stretch")

    if not (analyze_btn or st.session_state.get("has_run_once", False)):
        return
    st.session_state["has_run_once"] = True

    row = {key: st.session_state[key] for key in INPUT_KEYS}
    for flag in META_FLAGS:
        row[flag] = int(row[flag])
    input_df = build_features(pd.DataFrame([row]))
    text = input_df["combined_text"].iloc[0]
    if not text.strip():
        st.info("Paste at least a title or description to analyze.")
        return

    score = float(predict_scores(input_df, served, distilbert_bundle, model_name)[0])
    ml_tier = get_risk_tier(score, thresholds)
    hits = scan_text(text)
    final_tier, escalated = combine_tiers(ml_tier, hits)

    st.divider()
    v1, v2 = st.columns([1.4, 1])
    with v1:
        st.markdown(verdict_card_html(final_tier, ml_tier, score, escalated, len(hits)), unsafe_allow_html=True)
        st.markdown(score_bar_html(score, thresholds), unsafe_allow_html=True)
    with v2:
        m1, m2 = st.columns(2)
        m1.metric("ML risk score", f"{score * 100:.1f}")
        m2.metric("ML tier", f"{TIER_ICONS[ml_tier]} {ml_tier}")
        n_crit = sum(h.severity == CRITICAL for h in hits)
        m3, m4 = st.columns(2)
        m3.metric("Critical rules", n_crit)
        m4.metric("Warning rules", len(hits) - n_crit)
        st.caption(
            "The score ranks postings and is uncalibrated. We set the tier cut-offs on cross-validation "
            "data. Rules can raise a tier and cannot lower it."
        )

    red_flags, green_flags = explain_linear_text(served, input_df, top_k=15)
    highlights = [Highlight(s, e, "rule", f"Scam rule: {h.title}") for h in hits for s, e in h.spans]
    highlights += phrase_highlights(
        text, dict(zip(red_flags["Phrase"], red_flags["Contribution"], strict=False)), "red"
    )
    highlights += phrase_highlights(
        text, dict(zip(green_flags["Phrase"], green_flags["Contribution"], strict=False)), "green"
    )

    st.markdown("#### Where the risk comes from")
    st.markdown(HIGHLIGHT_LEGEND, unsafe_allow_html=True)
    st.markdown(
        '<div style="border:1px solid #414650;padding:14px 16px;line-height:1.7;max-height:320px;overflow:auto;">'
        + render_html(text, highlights)
        + "</div>",
        unsafe_allow_html=True,
    )

    r_col, m_col = st.columns([1.1, 1])
    with r_col:
        st.markdown("#### Scam-pattern rules (ID + EN)")
        if hits:
            st.markdown("".join(rule_card_html(h) for h in hits), unsafe_allow_html=True)
        else:
            st.caption("No scam-pattern rules fired.")
    with m_col:
        st.markdown("#### What the ML model reacted to")
        tab_red, tab_green, tab_meta = st.tabs(["Red-flag phrases", "Green-flag phrases", "Metadata influence"])
        with tab_red:
            if red_flags.empty:
                st.caption("No strong red-flag words or phrases.")
            else:
                st.dataframe(red_flags.head(8).round(4), width="stretch", hide_index=True)
        with tab_green:
            if green_flags.empty:
                st.caption("No strong green-flag words or phrases.")
            else:
                st.dataframe(green_flags.head(8).round(4), width="stretch", hide_index=True)
        with tab_meta:
            st.dataframe(
                compute_metadata_influence(row, score, served, distilbert_bundle, model_name),
                width="stretch",
                hide_index=True,
            )
            st.caption("Positive points: the current setting raises the score compared with its opposite.")
        if model_name == DISTILBERT_LABEL:
            st.warning("These phrases come from the Logistic Regression model, so they may disagree with DistilBERT.")
        else:
            st.caption(
                "Contribution = the word's weight in the served Logistic Regression × its TF-IDF value in this "
                "posting: its term in the model's log-odds, so a larger number pushes the score up more. "
                "Character 3-5-gram features also feed the score; the table lists whole words only."
            )

    with st.expander("🧾 Applicant safety checklist (before you apply)", expanded=final_tier != "Low Risk"):
        st.markdown(
            "- **Check the HR email & domain:** company recruiters write from the company domain and interview "
            "outside Telegram.\n"
            "- **Pay nothing up front:** skip any admin, training, uniform, medical or 'refundable' fee.\n"
            "- **Protect sensitive IDs:** do **not** send your **KTP, KK, bank PIN or OTP** before a signed contract.\n"
            "- **Cross-check the company:** official website, LinkedIn page, office address. For SMEs without a "
            "logo, call or visit them.\n"
            "- **Report it (Indonesia):** check or report a fraudster's bank account at "
            "[cekrekening.id](https://cekrekening.id); report financial losses to the Indonesia Anti-Scam Centre "
            "([iasc.ojk.go.id](https://iasc.ojk.go.id)); report scam content at "
            "[aduankonten.id](https://aduankonten.id)."
        )


# ----------------------------------------------------------------------------- tab 2: batch screening

_TRUE = {"1", "t", "true", "yes", "y", "ya"}


def _to_flag(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(_TRUE).astype(int)


def _excel_safe(series: pd.Series) -> pd.Series:
    """Neutralise CSV formula injection when moderators open the export in Excel."""
    s = series.fillna("").astype(str)
    return s.where(~s.str.match(r"^[=+\-@\t\r]"), "'" + s)


def score_batch(raw: pd.DataFrame, served, distilbert_bundle, model_name: str, thresholds: dict) -> pd.DataFrame:
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in META_FLAGS:
        if col in df.columns:
            df[col] = _to_flag(df[col])
    feats = build_features(df)
    scores = predict_scores(feats, served, distilbert_bundle, model_name)
    ml_tiers = [get_risk_tier(float(s), thresholds) for s in scores]
    hybrid = hybrid_assess(feats["combined_text"], ml_tiers)
    out = pd.DataFrame(
        {
            "Row": np.arange(1, len(df) + 1),
            "Title": _excel_safe(feats["title"].str.slice(0, 90)),
            "ML_Score": np.round(scores * 100, 1),
        }
    )
    out = pd.concat([out, hybrid[["ML_Tier", "Rules_Triggered", "Final_Tier"]]], axis=1)
    out = out[["Row", "Final_Tier", "Title", "ML_Score", "ML_Tier", "Rules_Triggered"]]
    order = {"High Risk": 0, "Caution": 1, "Low Risk": 2}
    return out.sort_values(["Final_Tier", "ML_Score"], key=lambda s: s.map(order) if s.name == "Final_Tier" else -s)


def demo_batch_csv() -> bytes:
    cols = TEXT_FIELDS + META_FLAGS
    return pd.DataFrame(CHALLENGE_SET)[cols].to_csv(index=False).encode("utf-8")


def render_batch_tab(served, distilbert_bundle, model_name: str, thresholds: dict) -> None:
    st.markdown(
        "For **Career Development Centre (CDC) moderators** and job-board admins: upload many postings, get a "
        "triage list sorted by risk, and review the riskiest ones first. The app stores nothing."
    )
    with st.expander("CSV format"):
        st.markdown(
            "One row per posting. Text columns (any subset): `title`, `company_profile`, `description`, "
            "`requirements`. Optional flags (1/0, yes/no): `has_company_logo`, `telecommuting`, `has_salary`, "
            f"`has_questions`. Up to {BATCH_MAX_ROWS:,} rows."
        )
        st.download_button("Download a sample CSV (12 ID/EN postings)", demo_batch_csv(), "sample_postings.csv")

    c1, c2 = st.columns([3, 1])
    uploaded = c1.file_uploader("Upload postings CSV", type=["csv"])
    use_demo = c2.button("Use sample batch", width="stretch")
    if use_demo:
        st.session_state["batch_demo"] = True
    if uploaded is None and not st.session_state.get("batch_demo"):
        return

    try:
        raw = pd.read_csv(uploaded) if uploaded is not None else pd.read_csv(io.BytesIO(demo_batch_csv()))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        st.error(f"Could not read that CSV: {exc}")
        return
    if raw.empty:
        st.warning("The CSV has no rows.")
        return
    if not set(c.strip().lower() for c in raw.columns) & set(TEXT_FIELDS):
        st.error(f"The CSV needs at least one of these columns: {', '.join(TEXT_FIELDS)}.")
        return
    if len(raw) > BATCH_MAX_ROWS:
        st.warning(f"The app scores the first {BATCH_MAX_ROWS:,} rows.")
        raw = raw.head(BATCH_MAX_ROWS)

    result = score_batch(raw, served, distilbert_bundle, model_name, thresholds)
    counts = result["Final_Tier"].value_counts()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Postings", len(result))
    k2.metric("🔴 High Risk", int(counts.get("High Risk", 0)))
    k3.metric("🟠 Caution", int(counts.get("Caution", 0)))
    k4.metric("🟢 Low Risk", int(counts.get("Low Risk", 0)))
    st.dataframe(
        result,
        width="stretch",
        hide_index=True,
        column_config={
            "Final_Tier": st.column_config.TextColumn("Final tier"),
            "ML_Score": st.column_config.ProgressColumn("ML score", min_value=0, max_value=100, format="%.1f"),
            "Rules_Triggered": st.column_config.TextColumn("Rules triggered", width="large"),
        },
    )
    st.download_button(
        "Download triage CSV", result.to_csv(index=False).encode("utf-8"), "triage_results.csv", type="primary"
    )
    st.caption("A triage aid: review each flagged posting yourself before you act on it.")


# ----------------------------------------------------------------------------- tab 3: performance & ethics


def fpr_chart(fairness_df: pd.DataFrame, title: str):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fpr = fairness_df["False_Positive_Rate"] * 100
    err = np.vstack([fpr - fairness_df["FPR_95CI_Low"] * 100, fairness_df["FPR_95CI_High"] * 100 - fpr]).clip(min=0)
    ax.barh(fairness_df["Subgroup"], fpr, xerr=err, color="#f8b17f", ecolor="#d3dae6", capsize=3)
    ax.set_xlabel("False positive rate (%) with 95% CI", color="#b2bbca")
    ax.set_title(title, color="#d3dae6")
    ax.tick_params(colors="#b2bbca")
    for spine in ax.spines.values():
        spine.set_color("#414650")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def render_performance_tab(metadata) -> None:
    st.subheader("1 · Evaluation without train/test leakage")
    st.markdown(
        f"We removed exact duplicates, then split by group so each employer and each copy-pasted scam sits on "
        f"one side. We compared models with **{metadata.get('cv_folds', 5)}-fold group cross-validation** on the "
        f"train set, picked each threshold out-of-fold, and scored the test set "
        f"({metadata.get('test_size'):,} postings, {metadata.get('test_fraud')} scams) at the end."
    )
    ablation = read_csv_if_exists(OUTPUTS_DIR / "protocol_ablation.csv")
    if ablation is not None:
        st.markdown("**Our scores sit below most EMSCAD notebooks** (same model, three protocols):")
        st.dataframe(ablation, width="stretch", hide_index=True)
        st.caption(
            "A random split lets the model memorise employers and duplicated scams. "
            "The group split tests the model on employers it has not seen."
        )

    st.markdown("**Model comparison (test set)**")
    st.dataframe(pd.read_csv(OUTPUTS_DIR / "model_comparison.csv"), width="stretch", hide_index=True)
    st.caption(
        "About 95% of postings are legitimate, which inflates accuracy, so compare PR-AUC, recall and F1. The app "
        "serves Logistic Regression: near-best PR-AUC, and its per-word weights explain its scores."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix (served model, High-Risk threshold)**")
        cm_path = OUTPUTS_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
    with c2:
        st.markdown("**Top global red & green flag features**")
        st.dataframe(pd.read_csv(OUTPUTS_DIR / "top_logreg_features.csv"), width="stretch", hide_index=True, height=340)

    st.divider()
    st.subheader("2 · Rule layer: cost and benefit")
    hybrid_vs_ml = read_csv_if_exists(OUTPUTS_DIR / "hybrid_vs_ml.csv")
    if hybrid_vs_ml is None:
        st.caption("Run `python src/evaluate_hybrid.py` to generate the hybrid evaluation.")
    else:
        st.dataframe(hybrid_vs_ml, width="stretch", hide_index=True)
        h1, h2 = st.columns(2)
        with h1:
            st.markdown("**Rule hit rates (test set)**")
            st.dataframe(read_csv_if_exists(OUTPUTS_DIR / "rule_hits.csv"), width="stretch", hide_index=True)
        with h2:
            st.markdown("**Challenge set: 12 Indonesian/English postings we wrote** (a regression test)")
            st.dataframe(
                read_csv_if_exists(OUTPUTS_DIR / "challenge_set_results.csv"), width="stretch", hide_index=True
            )

    st.divider()
    st.subheader("3 · Fairness: false positives on SME-style postings")
    fairness_df = pd.read_csv(OUTPUTS_DIR / "fairness_report.csv")
    hybrid_fair = read_csv_if_exists(OUTPUTS_DIR / "hybrid_fairness.csv")
    f1c, f2c = st.columns([1.2, 1])
    with f1c:
        st.markdown("**ML model, High-Risk false positive rate with 95% Wilson CI**")
        st.dataframe(fairness_df, width="stretch", hide_index=True)
        if hybrid_fair is not None:
            st.markdown("**Hybrid (ML + rules)**")
            st.dataframe(hybrid_fair, width="stretch", hide_index=True)
        st.caption(
            '"SME-style" is a proxy (short + no logo + no salary): EMSCAD has no company-size label. '
            "Small subgroups give wide intervals, so read the CI alongside the point estimate."
        )
    with f2c:
        st.pyplot(fpr_chart(fairness_df, "ML model: FPR by subgroup"), width="stretch")

    st.divider()
    st.subheader("4 · Evasion: faking metadata")
    robustness = read_csv_if_exists(OUTPUTS_DIR / "hybrid_robustness.csv")
    if robustness is None:
        robustness = read_csv_if_exists(OUTPUTS_DIR / "robustness_report.csv")
    if robustness is not None:
        st.dataframe(robustness, width="stretch", hide_index=True)
        st.caption(
            "We took real test-set scams flagged High Risk, added a logo, screening questions and/or a generic "
            "company profile, and scored them again. Evasion rate = share that drops below High Risk."
        )

    st.info(
        "**Known limitations:** we trained the ML model on English US postings from 2012-2014 (EMSCAD). The rule "
        "layer covers common Indonesian scam requests, and nobody has tested it on real labelled Indonesian "
        "postings yet. A scammer can fake a logo for free.\n\n"
        "**Human in the loop:** genuine SMEs often post short descriptions without a logo or salary. CekLoker gives "
        "applicants and CDC moderators an **early-warning triage signal**; a person decides what happens next.\n\n"
        "**Privacy:** the app stores nothing and calls no external API. The server running this app processes "
        "your text in memory."
    )


# ----------------------------------------------------------------------------- main


def render_header(metadata) -> None:
    st.markdown(
        f"""
<div style="padding:4px 0 10px 0;">
  <div style="font-size:2.2rem;font-weight:800;color:#d3dae6;line-height:1.1;">🛡️ {APP_NAME}</div>
  <div style="font-size:1.05rem;color:#b2bbca;margin-top:4px;">
    Hybrid early-warning system for fake job postings: an explainable ML model plus bilingual
    (Indonesian + English) scam-pattern rules.
  </div>
</div>""",
        unsafe_allow_html=True,
    )
    chips = [
        f"{metadata.get('train_size', 0) + metadata.get('test_size', 0):,} postings after dedup",
        "Leakage-free group split",
        "Fairness & evasion audited",
        "Stores nothing",
    ]
    st.markdown(
        " ".join(
            f'<span style="display:inline-block;border:1px solid #414650;padding:2px 10px;margin:0 6px 6px 0;'
            f'font-size:.8rem;color:#99befa;">{c}</span>'
            for c in chips
        ),
        unsafe_allow_html=True,
    )


def main():
    require_authentication()
    metadata, served, distilbert_bundle = load_artifacts()
    render_header(metadata)

    served_name = metadata.get("served_model", "Logistic Regression")
    model_options = [served_name] + ([DISTILBERT_LABEL] if distilbert_bundle is not None else [])
    model_name = st.sidebar.selectbox("Active ML model", model_options)
    all_thresholds = metadata["risk_thresholds"]
    thresholds = all_thresholds.get(model_name, all_thresholds[served_name])

    st.sidebar.markdown(
        "**Verdict logic**\n\n"
        f"1. The ML model scores the posting → 🟢 < {thresholds['caution'] * 100:.1f} ≤ 🟠 < "
        f"{thresholds['high'] * 100:.1f} ≤ 🔴\n"
        "2. Scam-pattern rules scan the text (ID + EN)\n"
        "3. Final tier = the higher of the two: **1 critical rule → 🔴**, **2 warning rules → 🟠 at least**\n\n"
        f"🔴 cut-off = max-F1 on cross-validation. 🟠 cut-off still catches "
        f"{thresholds.get('caution_target_recall', CAUTION_RECALL):.0%} of scams."
    )
    if st.session_state.get("authenticated", False):
        st.sidebar.divider()
        if st.sidebar.button("Log out", width="stretch"):
            logout_user()
            st.rerun()

    tab1, tab2, tab3 = st.tabs(["🔎 Analyze a posting", "📦 Batch screening", "📊 Performance & AI ethics"])
    with tab1:
        render_detection_tab(served, distilbert_bundle, model_name, thresholds)
    with tab2:
        render_batch_tab(served, distilbert_bundle, model_name, thresholds)
    with tab3:
        render_performance_tab(metadata)


if __name__ == "__main__":
    main()
