"""Render a posting as HTML with the model's red/green phrases and the rule matches highlighted.

All user text is HTML-escaped segment by segment, so pasted markup can never be
injected into the page; only our own <mark> tags are emitted.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

# Higher number wins when two highlights overlap.
KIND_PRIORITY = {"green": 1, "red": 2, "rule": 3}
KIND_STYLE = {
    "rule": "background:rgba(248,131,137,.38);border-bottom:2px solid #f88389;",
    "red": "background:rgba(248,177,127,.30);",
    "green": "background:rgba(167,213,174,.28);",
}


@dataclass(frozen=True)
class Highlight:
    start: int
    end: int
    kind: str  # "rule" | "red" | "green"
    tooltip: str


def phrase_pattern(phrase: str) -> re.Pattern | None:
    """Regex for a TF-IDF n-gram. Tokens may be separated by any non-word characters,
    mirroring the vectorizer's tokenisation ("data-entry" matches "data entry")."""
    tokens = [t for t in re.split(r"\W+", phrase) if t]
    if not tokens:
        return None
    return re.compile(r"\b" + r"\W+".join(re.escape(t) for t in tokens) + r"\b", re.IGNORECASE)


def phrase_highlights(text: str, phrases: dict[str, float], kind: str) -> list[Highlight]:
    """Locate each phrase (with its contribution) in the text."""
    out = []
    for phrase, contribution in phrases.items():
        pattern = phrase_pattern(phrase)
        if pattern is None:
            continue
        label = "Model red flag" if kind == "red" else "Model green flag"
        for m in pattern.finditer(text):
            out.append(Highlight(m.start(), m.end(), kind, f"{label} '{phrase}' ({contribution:+.2f})"))
    return out


def render_html(text: str, highlights: list[Highlight]) -> str:
    """Escape `text` and wrap highlighted spans in <mark>; newlines become <br>."""
    if not text:
        return ""
    owner = [-1] * len(text)
    for i, h in enumerate(highlights):
        for pos in range(max(0, h.start), min(len(text), h.end)):
            current = owner[pos]
            if current == -1 or KIND_PRIORITY[h.kind] > KIND_PRIORITY[highlights[current].kind]:
                owner[pos] = i

    parts = []
    seg_start = 0
    for pos in range(1, len(text) + 1):
        if pos == len(text) or owner[pos] != owner[seg_start]:
            segment = html.escape(text[seg_start:pos]).replace("\n", "<br>")
            idx = owner[seg_start]
            if idx == -1:
                parts.append(segment)
            else:
                h = highlights[idx]
                parts.append(
                    f'<mark style="{KIND_STYLE[h.kind]}color:inherit;padding:0 2px;border-radius:2px;" '
                    f'title="{html.escape(h.tooltip, quote=True)}">{segment}</mark>'
                )
            seg_start = pos
    return "".join(parts)
