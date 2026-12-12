"""Bilingual scam-pattern rules and the hybrid escalation policy."""

import pandas as pd
import pytest

from src.challenge_set import CHALLENGE_SET
from src.core import build_features
from src.scam_rules import RULES, combine_tiers, hybrid_assess, rule_floor, scan_text


def fired(text: str) -> set[str]:
    return {h.rule_id for h in scan_text(text)}


@pytest.mark.parametrize(
    ("text", "rule_id"),
    [
        ("Please pay a small $45 refundable admin fee to start", "upfront_fee"),
        ("Peserta wajib membayar biaya pendaftaran Rp150.000", "upfront_fee"),
        ("Ada uang jaminan seragam yang harus ditransfer", "upfront_fee"),
        ("Send your bank account details to HR", "sensitive_data"),
        ("Kirim nomor rekening dan kode OTP ke admin", "sensitive_data"),
        ("Cukup like dan share postingan, komisi per tugas", "task_scam"),
        ("Rate products online to earn commission", "task_scam"),
        ("We will send you a check to purchase equipment", "cheque_reshipping"),
        ("Contact our recruiter on Telegram", "off_platform_contact"),
        ("Kirim CV via WA ke 0812", "off_platform_contact"),
        ("Email hr.recruit.team@gmail.com today", "free_email"),
        ("Earn $800-$3,500 weekly guaranteed", "unrealistic_pay"),
        ("Gaji 5 Juta/Minggu", "unrealistic_pay"),
        ("Tanpa pengalaman, 1-2 jam sehari", "too_easy"),
        ("Dibutuhkan segera, langsung kerja!", "pressure"),
        ("Kirim foto KTP dan selfie", "id_documents_early"),
    ],
)
def test_rule_fires(text, rule_id):
    assert rule_id in fired(text)


@pytest.mark.parametrize(
    "text",
    [
        "We never charge an application fee.",
        "Seluruh proses rekrutmen tidak dipungut biaya pendaftaran apa pun.",
        "Biaya pendaftaran gratis untuk semua peserta.",
        "There is no registration fee for this program.",
        "The company will cover the application fee of $75.",
        "Biaya pelatihan ditanggung perusahaan.",
    ],
)
def test_negated_fee_is_ignored(text):
    assert "upfront_fee" not in fired(text)


@pytest.mark.parametrize(
    "text",
    [
        "Build SQL queries and maintain weekly dashboards with the product team.",
        "Mencatat jurnal harian, rekonsiliasi bank, dan menyusun laporan keuangan bulanan.",
        "Payroll is paid monthly by bank transfer after you sign the contract.",
        "Competitive salary, health insurance and a training budget.",
    ],
)
def test_ordinary_postings_fire_nothing(text):
    assert fired(text) == set()


def test_rule_ids_are_unique_and_severities_valid():
    ids = [r.rule_id for r in RULES]
    assert len(ids) == len(set(ids))
    assert {r.severity for r in RULES} <= {"critical", "warning"}


def test_one_warning_alone_never_escalates():
    hits = scan_text("Kirim CV via WA ke 0812-3456-7890")
    assert rule_floor(hits) is None
    assert combine_tiers("Low Risk", hits) == ("Low Risk", False)


def test_two_warnings_raise_to_caution():
    hits = scan_text("Contact us on WhatsApp. Immediate start!")
    assert combine_tiers("Low Risk", hits) == ("Caution", True)


def test_one_critical_rule_raises_to_high_risk():
    hits = scan_text("Bayar biaya pendaftaran dulu ya")
    assert combine_tiers("Low Risk", hits) == ("High Risk", True)


def test_rules_never_lower_the_model_tier():
    assert combine_tiers("High Risk", []) == ("High Risk", False)
    assert combine_tiers("High Risk", scan_text("via WA, langsung kerja")) == ("High Risk", False)


def test_evidence_is_the_matched_text():
    hit = next(h for h in scan_text("Wajib bayar Biaya Pendaftaran sekarang") if h.rule_id == "upfront_fee")
    assert any("Biaya Pendaftaran" in e for e in hit.evidence)
    s, e = hit.spans[0]
    assert "Wajib bayar Biaya Pendaftaran sekarang"[s:e] in hit.evidence


def test_challenge_set_hybrid_tiers():
    """Indonesian scams that the ML model alone misses must be caught by the hybrid layer,
    and legitimate SMEs that recruit over WhatsApp must not be escalated by the rules."""
    df = build_features(pd.DataFrame(CHALLENGE_SET))
    result = hybrid_assess(df["combined_text"], ["Low Risk"] * len(df))  # worst case: the model sees nothing
    result["Probe"] = df["Probe"].values
    result["Expected"] = df["Expected"].values
    by_probe = result.set_index("Probe")["Final_Tier"]

    assert by_probe["Same ID task scam + faked logo & profile"] == "High Risk"
    assert by_probe["ID overseas job, 'medical check-up' fee"] == "High Risk"
    assert by_probe["EN fake-cheque equipment scam"] == "High Risk"
    assert by_probe["ID 'admin input data' via Telegram"] == "Caution"
    legit = result[result["Expected"] == "Legit"]
    assert (legit["Final_Tier"] == "Low Risk").all(), legit
