"""The contribution chart uses one bar colour per theme, taken from config.toml."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_SOURCE = (ROOT / "app.py").read_text(encoding="utf-8")
THEME = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(foreground: str, background: str) -> float:
    lighter, darker = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def _bar_colors() -> dict[str, str]:
    for node in ast.parse(APP_SOURCE).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CHART_BAR_COLOR":
            return ast.literal_eval(node.value)
    raise AssertionError("CHART_BAR_COLOR is missing")


def test_bar_colours_are_the_theme_primary_colours():
    colors = _bar_colors()
    assert colors["light"].upper() == THEME["light"]["primaryColor"].upper()
    assert colors["dark"].upper() == THEME["dark"]["primaryColor"].upper()


def test_bars_are_visible_on_their_card():
    colors = _bar_colors()
    # WCAG 1.4.11: graphical objects need at least 3:1 against their background.
    assert _contrast(colors["light"], THEME["light"]["secondaryBackgroundColor"]) >= 3
    assert _contrast(colors["dark"], THEME["dark"]["secondaryBackgroundColor"]) >= 3


def test_the_chart_takes_a_single_colour():
    assert "SIGNAL_COLORS" not in APP_SOURCE  # a one-series bar chart uses one colour only
    assert '"color": [CHART_BAR_COLOR[' in APP_SOURCE
