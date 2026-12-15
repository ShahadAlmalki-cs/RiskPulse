"""Theme colours follow the active Streamlit theme, not the operating-system preference."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
THEME = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]


def _hex(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def test_css_does_not_follow_the_os_colour_scheme():
    # An OS "dark" preference can disagree with the theme chosen in Streamlit.
    assert "@media (prefers-color-scheme" not in APP_SOURCE


def test_css_does_not_depend_on_streamlit_css_variables():
    # Streamlit publishes no --st-* variables; a var(--st-...) token silently
    # falls back to its light hex value in dark mode.
    assert "var(--st-" not in APP_SOURCE


def test_dark_tokens_are_injected_once_from_python():
    assert APP_SOURCE.count("/*@dark-tokens@*/") == 2  # marker in CARD_CSS + the replace call
    assert "card_css(is_dark_theme())" in APP_SOURCE
    assert "st.markdown(CARD_CSS" not in APP_SOURCE


def test_dark_outcome_colours_match_the_dark_theme_in_config_toml():
    dark = THEME["dark"]
    block = APP_SOURCE.split("DARK_TOKENS_CSS = ", 1)[1].split('"""\n', 2)[1]
    tokens = dict(re.findall(r"(--rp-[\w-]+):\s*(#[0-9A-Fa-f]{6})", block))
    assert tokens["--rp-ok"].upper() == dark["greenColor"].upper()
    assert tokens["--rp-warn"].upper() == dark["yellowColor"].upper()
    assert tokens["--rp-bad"].upper() == dark["redColor"].upper()
    assert tokens["--rp-error"].upper() == dark["redTextColor"].upper()


def test_bridge_border_colours_match_config_toml():
    bridge = APP_SOURCE.split("THEME_TOKEN_BRIDGE = ", 1)[1]
    found = re.findall(r"border: \{ r: (\d+), g: (\d+), b: (\d+), a: 1 \}", bridge)
    assert [_hex(*map(int, rgb)) for rgb in found] == [
        THEME["light"]["borderColor"].upper(),
        THEME["dark"]["borderColor"].upper(),
    ]
    assert "set('--rp-border', ramp.border)" in bridge
