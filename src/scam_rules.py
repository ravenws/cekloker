"""Bilingual (Indonesian + English) scam-pattern rules: the second layer of the hybrid detector.

Why a rule layer next to the ML model?
- The model was trained on EMSCAD (English, US, 2012-2014). It has never seen
  Indonesian text, so an Indonesian scam is only caught through its metadata,
  and metadata (logo, company profile) is cheap for a scammer to fake.
- The things a scam *must* eventually ask for (money up front, bank/ID details,
  "like & share" tasks, a fake cheque) are hard to hide, language-specific and
  well documented in public scam advisories. They make good, auditable rules.

Design choices:
- Rules only ESCALATE the model's tier, never lower it.
- "critical" rules describe the scam's payload (asking for money or secrets).
  One critical hit raises the posting to High Risk.
- "warning" rules are soft signals that legitimate employers also use (many
  Indonesian SMEs genuinely recruit over WhatsApp). One warning alone does
  nothing; two distinct warnings raise the posting to Caution.
- A match preceded by a negation ("no registration fee", "tidak dipungut biaya")
  or followed by "gratis/free/ditanggung" is ignored.

Rules were written from public scam advisories. After a first test-set run
they were narrowed using evidence from the EMSCAD train split only (e.g.
"mystery shopper" and the company name "MoneyGram" fired on legitimate train
postings). The test set was then scored once more and its numbers did not
change (see src/evaluate_hybrid.py and outputs/).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

TIER_ORDER = ["Low Risk", "Caution", "High Risk"]
CRITICAL = "critical"
WARNING = "warning"
WARNINGS_FOR_CAUTION = 2

_NEGATION_BEFORE = re.compile(
    r"\b(no|never|not|without|free of|zero|tidak(?:\s+ada)?|tanpa|bebas|bukan|tak|"
    r"cover(?:s|ed)?|reimburs\w*|waive[sd]?)\b[\w\s,/-]{0,25}$",
    re.IGNORECASE,
)
_FREE_AFTER = re.compile(
    r"^\W{0,3}\s*(gratis|free|rp\.?\s*0\b|nol\b|ditanggung|covered|reimbursed|waived|paid\s+by)", re.IGNORECASE
)


@dataclass(frozen=True)
class Rule:
    rule_id: str
    severity: str
    title: str
    why: str
    patterns: tuple[str, ...]
    negatable: bool = True
    _compiled: tuple[re.Pattern, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "_compiled", tuple(re.compile(p, re.IGNORECASE) for p in self.patterns))

    def find(self, text: str) -> list[tuple[int, int]]:
        spans = []
        for pattern in self._compiled:
            for m in pattern.finditer(text):
                if self.negatable and _is_negated(text, m.start(), m.end()):
                    continue
                spans.append((m.start(), m.end()))
        return sorted(set(spans))


@dataclass(frozen=True)
class RuleHit:
    rule_id: str
    severity: str
    title: str
    why: str
    evidence: tuple[str, ...]
    spans: tuple[tuple[int, int], ...]


def _is_negated(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 40) : start]
    after = text[end : end + 15]
    return bool(_NEGATION_BEFORE.search(before) or _FREE_AFTER.search(after))


RULES: tuple[Rule, ...] = (
    # ---------------- critical: the scam's payload ----------------
    Rule(
        "upfront_fee",
        CRITICAL,
        "Asks the applicant to pay up front",
        "Employers pay their own hiring costs. A request for a registration, admin, training, uniform "
        "or 'refundable' fee is how most job scams take your money.",
        (
            r"\b(registration|application|admin(?:istration|istrative)?|processing|training|onboarding|starter|"
            r"uniform|placement|activation|enrollment|enrolment)\s+(fee|deposit|charge)s?\b",
            r"\brefundable\s+(fee|deposit|payment|amount)\b",
            r"\bpay\s+(a|an|the)?\s*(small\s+)?(one[- ]time\s+)?(fee|deposit)\b",
            r"\bbiaya\s+(pendaftaran|registrasi|admin(?:istrasi)?|pelatihan|training|seragam|deposit|aktivasi|"
            r"medical|medis|tes|psikotes|pembuatan\s+id|proses|penempatan|keanggotaan)\b",
            r"\buang\s+(jaminan|pendaftaran|deposit|administrasi|muka)\b",
            r"\b(transfer|bayar|setor)\s+(dulu|terlebih\s+dahulu|deposit|biaya)\b",
        ),
    ),
    Rule(
        "sensitive_data",
        CRITICAL,
        "Asks for bank, card or OTP details",
        "An employer needs your bank account number for payroll after you sign, and needs your PIN, "
        "OTP or card number at no stage. Scammers use them to empty accounts or open loans in your name.",
        (
            r"\bbank\s+(account|acct)\s+(details|number|information|info|login)\b",
            r"\b(credit|debit|atm)\s+card\s+(details|number|information|info|photo)\b",
            r"\b(otp|one[- ]time\s+password|kode\s+(otp|verifikasi))\b",
            r"\b(pin)\s+(atm|bank|m-?banking|kartu)\b",
            r"\b(nomor|no\.?)\s*rekening\b",
            r"\b(kirim|kirimkan|foto|serahkan)\s+(kartu\s+)?(atm|buku\s+tabungan)\b",
        ),
    ),
    Rule(
        "task_scam",
        CRITICAL,
        "Pay-per-task 'like & share' scheme",
        "Task scammers pay you small amounts to like, follow or rate content, then ask you to 'top up' "
        "or 'deposit' money to unlock bigger tasks.",
        (
            r"\blike\s+(and|&|dan)\s+(share|follow|subscribe|comment)\b",
            r"\b(cukup|hanya|tinggal)\s+(like|follow|subscribe|share|rating|klik)\b",
            r"\bkomisi\s+per\s+(tugas|task|order|klik)\b",
            r"\bcommission\s+per\s+(task|order|click)\b",
            r"\b(rate|review|rating)\s+(products|apps|hotels|produk)\s+(online\s+)?(to|and|untuk|dan)\s+"
            r"(earn|dapat)",
            r"\bcomplete\s+(simple\s+)?(online\s+)?tasks\s+(to|and)\s+earn\b",
            r"\b(boost|optimi[sz]e)\s+(orders|ratings|apps)\b",
            r"\b(top[- ]?up|isi\s+saldo)\s+(to|untuk)\s+(unlock|membuka|naik)\b",
        ),
    ),
    Rule(
        "cheque_reshipping",
        CRITICAL,
        "Fake-cheque, equipment or reshipping scheme",
        "The scammer sends you a cheque for 'equipment' and asks you to forward part of the money or "
        "parcels. The cheque bounces days later and you owe the bank.",
        (
            r"\b(equipment|starter|office)\s+(check|cheque)\b",
            r"\bsend\s+you\s+a\s+(check|cheque)\b",
            r"\b(check|cheque)\s+(to|for)\s+(purchase|buy)\b",
            r"\b(reship(ping)?|re-ship(ping)?|package\s+forwarding|parcel\s+forwarding)\b",
            r"\bwire\s+(the\s+)?(money|funds|remaining|balance)\b",
            r"\b(via|through|by)\s+(western\s+union|moneygram)\b",
        ),
    ),
    # ---------------- warning: soft signals ----------------
    Rule(
        "off_platform_contact",
        WARNING,
        "Moves the conversation to WhatsApp / Telegram",
        "Scammers avoid company email and job boards. Many legitimate Indonesian SMEs also recruit over "
        "WhatsApp, so this signal needs a second warning to count.",
        (
            r"\b(whats\s?app|telegram|wa\.me|t\.me|wechat|kakao(talk)?)\b",
            r"\b(hubungi|chat|kirim(kan)?|via|lewat|ke)\s+wa\b",
        ),
        negatable=False,
    ),
    Rule(
        "free_email",
        WARNING,
        "Recruiter uses a free email account",
        "HR teams at registered companies write from the company domain. A scammer can open a Gmail or "
        "Yahoo account in a minute.",
        (
            r"[\w.+-]+@(gmail|yahoo|ymail|hotmail|outlook|live|aol|proton(mail)?|icloud)\.(com|co\.id|me)\b",
            r"\b(via|on|to|or|ke|lewat|atau)\s+(our\s+)?(gmail|yahoo)\b",
        ),
        negatable=False,
    ),
    Rule(
        "unrealistic_pay",
        WARNING,
        "Unrealistic pay for the effort",
        "The posting promises weekly or daily pay far above the market, 'guaranteed income' or "
        "'unlimited earnings' for simple work.",
        (
            r"\$\s?\d{1,3}(,\d{3})+\s*\+?\s*(/|per|a)\s*(week|day|wk)\b",
            r"\$\s?\d[\d,]*\s*-\s*\$\s?\d[\d,]*\s*(/|per|a)?\s*(weekly|daily|week|day)\b",
            r"\bguaranteed\s+(income|pay|earnings|salary|money)\b",
            r"\b(unlimited|passive)\s+(income|earnings?)\b",
            r"\b(earn|make)\s+(extra\s+)?(cash|money)\s+(fast|quickly|easily|from\s+home)\b",
            r"\b(gaji|penghasilan|income)\s+(rp\.?\s*)?\d+[\d.,]*\s*(juta|jt)\s*(/|per)\s*(minggu|hari)\b",
            r"\b(rp\.?\s*)?\d+[\d.,]*\s*(juta|jt)\s*(/|per)\s*(minggu|hari)\b",
            r"\bpenghasilan\s+(jutaan|puluhan\s+juta|tak\s+terbatas)\b",
        ),
        negatable=False,
    ),
    Rule(
        "too_easy",
        WARNING,
        "Too easy to be true",
        "No experience, two hours a day, from your phone. Scammers pair this hook with unrealistic pay.",
        (
            r"\bno\s+(experience|skills?)\s+(needed|necessary|required)\b",
            r"\b\d\s*-\s*\d\s+hours?\s+(a|per)\s+day\b",
            r"\btanpa\s+(pengalaman|modal|syarat)\b",
            r"\b\d\s*-\s*\d\s+jam\s+(sehari|per\s+hari)\b",
            r"\bkerja\s+(santai|dari\s+hp|via\s+hp)\b",
            r"\bbisa\s+disambi\b",
        ),
        negatable=False,
    ),
    Rule(
        "pressure",
        WARNING,
        "Pressure to start today",
        "Scammers rush you so you skip checking the company.",
        (
            r"\bimmediate\s+start\b",
            r"\bstart\s+(today|immediately)\b",
            r"\blimited\s+(slots|spots|seats)\b",
            r"\bact\s+now\b",
            r"\b(dibutuhkan|dicari)\s+segera\b",
            r"\blangsung\s+kerja\b",
            r"\bkuota\s+terbatas\b",
            r"\bhari\s+ini\s+juga\b",
        ),
        negatable=False,
    ),
    Rule(
        "id_documents_early",
        WARNING,
        "Wants ID documents over chat",
        "A scammer who holds your KTP, KK or passport photo can take out illegal online loans in your "
        "name. Employers ask for a KTP copy at the formal hiring stage, after the interview.",
        (
            r"\b(foto|kirim(kan)?|scan|upload)\s+(foto\s+)?(ktp|kk|kartu\s+keluarga|paspor|selfie\s+(dengan|pegang)\s+ktp)\b",
            r"\b(photo|picture|scan|copy)\s+of\s+(your\s+)?(id|id\s+card|passport|driver'?s\s+licen[cs]e)\b",
            r"\bid\s+card\s+(photo|picture|scan)\b",
        ),
        negatable=False,
    ),
)

RULES_BY_ID = {rule.rule_id: rule for rule in RULES}


def _snippet(text: str, start: int, end: int, pad: int = 30) -> str:
    left = max(0, start - pad)
    right = min(len(text), end + pad)
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return prefix + " ".join(text[left:right].split()) + suffix


def scan_text(text: str) -> list[RuleHit]:
    """Return one RuleHit per rule that fires on `text`, critical rules first."""
    text = text or ""
    hits = []
    for rule in RULES:
        spans = rule.find(text)
        if spans:
            evidence = tuple(dict.fromkeys(text[s:e] for s, e in spans))
            hits.append(
                RuleHit(
                    rule_id=rule.rule_id,
                    severity=rule.severity,
                    title=rule.title,
                    why=rule.why,
                    evidence=evidence[:3],
                    spans=tuple(spans),
                )
            )
    hits.sort(key=lambda h: (h.severity != CRITICAL, RULES.index(RULES_BY_ID[h.rule_id])))
    return hits


def rule_floor(hits: list[RuleHit]) -> str | None:
    """Minimum tier the rules alone justify (None = rules add nothing)."""
    if any(h.severity == CRITICAL for h in hits):
        return "High Risk"
    if sum(h.severity == WARNING for h in hits) >= WARNINGS_FOR_CAUTION:
        return "Caution"
    return None


def combine_tiers(ml_tier: str, hits: list[RuleHit]) -> tuple[str, bool]:
    """Hybrid verdict: the higher of the model's tier and the rule floor.

    Returns (final_tier, escalated_by_rules).
    """
    floor = rule_floor(hits)
    if floor is None or TIER_ORDER.index(floor) <= TIER_ORDER.index(ml_tier):
        return ml_tier, False
    return floor, True


def hybrid_assess(texts: pd.Series, ml_tiers: list[str]) -> pd.DataFrame:
    """Vectorised helper for batch scoring and evaluation."""
    rows = []
    for text, ml_tier in zip(texts, ml_tiers, strict=False):
        hits = scan_text(text)
        final, escalated = combine_tiers(ml_tier, hits)
        rows.append(
            {
                "ML_Tier": ml_tier,
                "Rules_Triggered": ", ".join(h.rule_id for h in hits),
                "Critical_Rules": sum(h.severity == CRITICAL for h in hits),
                "Warning_Rules": sum(h.severity == WARNING for h in hits),
                "Final_Tier": final,
                "Escalated_By_Rules": escalated,
            }
        )
    return pd.DataFrame(rows)
