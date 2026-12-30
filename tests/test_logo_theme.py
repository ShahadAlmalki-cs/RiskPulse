"""The sidebar/footer logo takes the theme text colour; no CSS filter may recolour it."""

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


def test_logo_follows_the_theme_text_colour():
    # currentColor is resolved by the browser, so a theme switch needs no rerun.
    assert 'fill="currentColor"' in APP_SOURCE
    assert 'stroke="currentColor"' in APP_SOURCE
    assert "st.context.theme" not in APP_SOURCE.split("def _logo")[1].split("LOGO_SVG = ")[0]