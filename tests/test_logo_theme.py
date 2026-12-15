"""The sidebar/footer logo is re-inked per theme in Python; CSS must not recolour it again."""

import re
from pathlib import Path

APP_SOURCE = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")


def test_no_css_filter_recolours_the_logo():
    # A filter on top of the re-inked logo turns the navy "Risk" wordmark near-white
    # on the light sidebar (1.2:1 contrast) and shifts the brand colours.
    logo_rules = re.findall(r"\.rp-logo\s*\{[^}]*\}", APP_SOURCE)
    assert logo_rules, "the .rp-logo rule disappeared"
    assert not any("filter" in rule for rule in logo_rules)
    assert "invert(" not in APP_SOURCE


def test_logo_is_re_inked_from_the_active_theme():
    assert "LOGO_SVG_SIDEBAR = LOGO_SVG if" in APP_SOURCE
    assert "LOGO_SVG_INK" in APP_SOURCE
