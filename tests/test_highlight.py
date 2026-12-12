"""Highlighted-evidence rendering: correctness and HTML safety."""

from src.highlight import Highlight, phrase_highlights, phrase_pattern, render_html


def test_user_markup_is_escaped():
    out = render_html('<script>alert("x")</script> pay fee', [Highlight(30, 37, "rule", "t")])
    assert "<script>" not in out
    assert "&lt;script&gt;" in out
    assert out.count("<mark") == 1


def test_tooltip_is_escaped():
    out = render_html("hello", [Highlight(0, 5, "red", '"><img src=x onerror=alert(1)>')])
    assert "<img" not in out


def test_rule_wins_over_model_flag_on_overlap():
    text = "pay the admin fee"
    out = render_html(text, [Highlight(8, 17, "red", "model"), Highlight(4, 17, "rule", "rule")])
    assert out.count("<mark") == 1
    assert 'title="rule"' in out


def test_bigram_matches_across_punctuation():
    pattern = phrase_pattern("data entry")
    assert pattern.search("Data-Entry clerk")
    assert not pattern.search("database entry")


def test_phrase_highlights_finds_every_occurrence():
    hs = phrase_highlights("money now, more money later", {"money": 1.5}, "red")
    assert len(hs) == 2 and all(h.kind == "red" for h in hs)


def test_newlines_become_breaks():
    assert render_html("a\nb", []) == "a<br>b"
