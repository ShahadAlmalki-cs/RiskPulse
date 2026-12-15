"""Each input problem is reported once: under its field, or in the page-level notice."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
APP_SOURCE = Path(APP_PATH).read_text(encoding="utf-8")


def _run_with(**fields: str) -> AppTest:
    app = AppTest.from_file(APP_PATH, default_timeout=60)
    app.run(timeout=60)
    for label, text in fields.items():
        next(w for w in app.sidebar.text_input if w.label == label).set_value(text)
    return app.run(timeout=60)


def _inline_messages(app: AppTest) -> list[str]:
    return [m.value for m in app.sidebar.markdown if "rp-field-error" in m.value]


def test_unreadable_text_is_reported_under_its_field_only():
    app = _run_with(Age="abc")
    assert app.exception == []
    assert any("Age must be a valid number" in text for text in _inline_messages(app))
    assert list(app.error) == []  # no second copy in the page-level notice
    assert app.button[0].disabled is True


def test_an_ambiguous_dot_number_is_reported_under_its_field_only():
    app = _run_with(**{"Annual income": "60.000"})
    assert any("ambiguous" in text for text in _inline_messages(app))
    assert list(app.error) == []


def test_an_out_of_range_value_uses_the_page_level_notice():
    app = _run_with(Age="150")
    assert _inline_messages(app) == []
    assert any("Age must be between" in error.value for error in app.error)
    assert app.button[0].disabled is True


def test_the_history_table_avoids_the_unsupported_printf_comma_flag():
    # sprintf.js, which Streamlit uses for printf formats, has no "," flag.
    assert 'format="$%,' not in APP_SOURCE
    assert '"Loan amount (USD)", format="localized"' in APP_SOURCE
