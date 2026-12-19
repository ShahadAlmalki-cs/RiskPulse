"""Input validation and UI-flow tests: app.py is run with Streamlit's ``AppTest``.

Widgets are looked up by label, not by position, so reordering the sidebar does not
silently point a test at the wrong control.
"""

import html as html_lib
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.artifacts import load_pipeline, predict_default_probability  # noqa: E402
from src.features import (  # noqa: E402
    inputs_fingerprint as _fingerprint,
    validate_inputs,
    with_policy_fields,
)
from src.risk import (  # noqa: E402
    RiskAssessment,
    blend_signals,
    calculate_model_confidence,
    correct_model_probability,
)

# Session-state keys used by app.py
ASSESSMENT_SESSION_KEY = "assessment"
INPUTS_SESSION_KEY = "assessment_inputs"
HISTORY_SESSION_KEY = "assessment_history"


def test_fingerprint_changes_when_loan_changes():
    base = {
        "person_age": 30, "person_income": 60000, "person_emp_length": 5.0,
        "person_home_ownership": "RENT", "cb_person_cred_hist_length": 5,
        "cb_person_default_on_file": "N", "loan_amnt": 10000, "loan_intent": "PERSONAL",
        "customer_name": "Sara",
    }
    changed = {**base, "loan_amnt": 30000}
    assert _fingerprint(base) != _fingerprint(changed)
    assert _fingerprint(base) == _fingerprint(dict(base))  # stable for identical inputs


def test_fingerprint_is_order_insensitive():
    a = {"loan_amnt": 10000, "person_age": 30}
    b = {"person_age": 30, "loan_amnt": 10000}
    assert _fingerprint(a) == _fingerprint(b)


# --- Input validation: zero / negative income blocks assessment --------------
APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

VALID_INPUT = {
    "person_age": 30,
    "person_income": 60_000,
    "person_emp_length": 5.0,
    "person_home_ownership": "RENT",
    "cb_person_cred_hist_length": 5,
    "cb_person_default_on_file": "N",
    "loan_amnt": 10_000,
    "loan_intent": "PERSONAL",
}


# Only rendered when an assessment is displayed (not the static methodology text).
# Each label must appear in the results area only (the sidebar preview also shows
# "Loan-to-income" and "Policy grade", so those are deliberately not listed).
# test_assessment_widgets_are_rendered_for_a_valid_assessment keeps this list honest.
ASSESSMENT_WIDGETS = (
    "Blended Risk Score",
    "Model Default Probability",
    "Model margin",
    "Risk score breakdown",
    "Recommended outcome",
    "Recommended next steps",
)


def _field(app: AppTest, label: str):
    return next(widget for widget in app.sidebar.text_input if widget.label == label)


RUN_BUTTON_LABEL = "Run assessment"
PRIOR_DEFAULT_LABEL = "Previous default on record"


def _run_button(app: AppTest):
    return next(button for button in app.button if button.label == RUN_BUTTON_LABEL)


def _selectbox(app: AppTest, label: str):
    return next(box for box in app.sidebar.selectbox if box.label == label)


def _set_income(app: AppTest, income_text: str) -> None:
    _field(app, "Annual income").set_value(income_text)


def _assess(app: AppTest, **changes) -> AppTest:
    """Set text fields, press Run assessment, return the run app."""
    for label, value in changes.items():
        _field(app, label.replace("_", " ")).set_value(str(value))
    _run_button(app).click()
    return _run(app)


def _new_app() -> AppTest:
    """A fresh, isolated app session."""
    return AppTest.from_file(APP_PATH, default_timeout=60)


def _run(app: AppTest) -> AppTest:
    return app.run(timeout=60)


def _assessment_state(app: AppTest) -> RiskAssessment | None:
    return app.session_state.get(ASSESSMENT_SESSION_KEY)


def _sidebar_errors(app: AppTest) -> str:
    """The inline error blocks rendered in the sidebar."""
    return "\n".join(
        value for value in (m.value for m in app.sidebar.markdown) if "rp-field-error" in value
    )


def _rendered_text(app: AppTest) -> str:
    parts = []
    for attribute in ("title", "header", "subheader", "markdown", "caption", "text"):
        for element in getattr(app, attribute, []):
            parts.append(str(getattr(element, "value", element)))
    # st.metric labels (e.g. "Model margin") are not markdown elements.
    for metric in getattr(app, "metric", []):
        parts.append(str(metric.label))
    return "\n".join(parts)


@pytest.mark.parametrize("income_text", ["0", "0.0", "-1", "-50000"])
def test_non_positive_income_blocks_assessment(income_text):
    """Zero or negative income: inline message, no score, no model output."""
    app = _new_app()
    _run(app)
    _run_button(app).click()
    _run(app)
    assert app.exception == []
    valid_assessment = _assessment_state(app)
    assert valid_assessment is not None
    history_before = list(app.session_state[HISTORY_SESSION_KEY])
    assert len(history_before) == 1

    _set_income(app, income_text)
    _run(app)

    # No traceback / ValueError surfaced to the user.
    assert app.exception == []

    # Message shown right under the field (inline markdown directly below it).
    assert "Annual income must be greater than 0." in _sidebar_errors(app)
    assert not any(
        "Annual income" in caption.value for caption in app.sidebar.caption
    )

    # Blocked assessment: the earlier result stays untouched, nothing new is added.
    assert _assessment_state(app) == valid_assessment
    assert list(app.session_state[HISTORY_SESSION_KEY]) == history_before

    # No Model Probability / Blended Risk Score / Policy Decision / LTI rendered.
    rendered = _rendered_text(app)
    for label in ASSESSMENT_WIDGETS:
        assert label not in rendered
    assert _run_button(app).disabled is True


@pytest.mark.parametrize("income_text", ["0", "-1"])
def test_non_positive_income_never_computes_lti(income_text):
    """Validation rejects the input before any division by income."""
    values = {**VALID_INPUT, "person_income": float(income_text)}
    with pytest.raises(ValueError, match="Annual income must be greater than zero"):
        validate_inputs(values)
    with pytest.raises(ValueError, match="Annual income must be greater than zero"):
        with_policy_fields(values)


def test_zero_income_leaves_no_stale_outputs():
    """After a valid run, zeroing the income must hide the previous result."""
    app = _new_app()
    _run(app)
    _run_button(app).click()
    _run(app)
    assert _assessment_state(app) is not None
    assert "Risk score breakdown" in _rendered_text(app)

    _set_income(app, "0")
    _run(app)

    assert app.exception == []
    rendered = _rendered_text(app)
    for label in ASSESSMENT_WIDGETS:
        assert label not in rendered
    assert "Annual income must be greater than 0." in _sidebar_errors(app)


def test_assessment_widgets_are_rendered_for_a_valid_assessment():
    """The negative checks above only mean something if every label really shows up."""
    app = _new_app()
    _run(app)
    _run_button(app).click()
    _run(app)

    assert app.exception == []
    rendered = _rendered_text(app)
    missing = [label for label in ASSESSMENT_WIDGETS if label not in rendered]
    assert not missing, f"ASSESSMENT_WIDGETS never rendered: {missing}"


def test_positive_income_still_assesses():
    """Correct inputs keep producing identical outputs (no behaviour change)."""
    app = _new_app()
    _run(app)
    _run_button(app).click()
    _run(app)
    first = _assessment_state(app)
    assert first is not None

    _run_button(app).click()
    _run(app)
    second = _assessment_state(app)

    assert app.exception == []
    assert second.model_probability == first.model_probability
    assert second.loan_to_income == first.loan_to_income
    assert second.loan_to_income == pytest.approx(10_000 / 60_000)
    assert second.decision in {"Approve", "Manual review", "Decline"}
    assert "Risk score breakdown" in _rendered_text(app)


# --- Redesign: decision hierarchy, all three outcomes, parity ---------------

def _reference(values: dict[str, object]) -> RiskAssessment:
    """The score exactly as the production code path computes it (no UI)."""
    raw = predict_default_probability(load_pipeline(), values)
    probability = correct_model_probability(raw)
    lti = float(with_policy_fields(values)["loan_percent_income"])
    contributions = blend_signals(probability, lti, str(values["cb_person_default_on_file"]))
    return RiskAssessment(
        model_probability=probability,
        raw_model_probability=raw,
        model_confidence=calculate_model_confidence(probability),
        loan_to_income=lti,
        loan_grade="?",
        loan_grade_reason="",
        contributions=contributions,
    )


# The expected decisions depend on the saved model's probabilities (not only on the
# policy rules), so after retraining re-check that each case still lands in its band.
OUTCOME_CASES = {
    # income, loan, prior default -> expected policy decision
    "Approve": (80_000, 5_000, "N"),
    "Manual review": (50_000, 10_000, "Y"),
    "Decline": (30_000, 200_000, "Y"),
}


@pytest.mark.parametrize("expected", list(OUTCOME_CASES))
def test_each_policy_outcome_renders(expected):
    """Approve, Manual review and Decline each display with their own styling."""
    income, loan, prior = OUTCOME_CASES[expected]
    app = _new_app()
    _run(app)
    _field(app, "Annual income").set_value(str(income))
    _field(app, "Loan amount").set_value(str(loan))
    _selectbox(app, PRIOR_DEFAULT_LABEL).set_value(prior)
    _run_button(app).click()
    _run(app)

    assert app.exception == []
    assessment = _assessment_state(app)
    assert assessment is not None
    assert assessment.decision == expected

    # The decision is the headline, rendered in the result hero.
    hero = [m.value for m in app.main.markdown if 'class="rp-hero"' in m.value]
    assert len(hero) == 1
    assert f'class="rp-hero-title">{expected}<' in hero[0]
    hero = [hero[0]]

    # Only the band that matches this outcome is highlighted.
    band_class = {"Approve": "ok", "Manual review": "review", "Decline": "bad"}[expected]
    assert f"rp-ladder-band--{band_class} band-on" in hero[0]
    assert hero[0].count("band-on") == 1


@pytest.mark.parametrize("expected", list(OUTCOME_CASES))
def test_displayed_scores_match_model_and_policy(expected):
    """The redesign changed presentation only: every number is unchanged."""
    income, loan, prior = OUTCOME_CASES[expected]
    app = _new_app()
    _run(app)
    _field(app, "Annual income").set_value(str(income))
    _field(app, "Loan amount").set_value(str(loan))
    _selectbox(app, PRIOR_DEFAULT_LABEL).set_value(prior)
    _run_button(app).click()
    _run(app)

    shown = _assessment_state(app)
    values = {**VALID_INPUT, "person_income": income, "loan_amnt": loan,
              "cb_person_default_on_file": prior}
    expected_assessment = _reference(values)

    assert shown.model_probability == pytest.approx(expected_assessment.model_probability)
    assert shown.raw_model_probability == pytest.approx(expected_assessment.raw_model_probability)
    assert shown.loan_to_income == pytest.approx(expected_assessment.loan_to_income)
    assert shown.model_confidence == pytest.approx(expected_assessment.model_confidence)
    assert [c.points for c in shown.contributions] == pytest.approx(
        [c.points for c in expected_assessment.contributions]
    )
    assert shown.score == pytest.approx(expected_assessment.score)
    assert shown.decision == expected


def test_model_and_blended_scores_are_visually_distinct():
    """Model probability and blended policy score carry different labels/tags."""
    app = _new_app()
    _run(app)
    _run_button(app).click()
    _run(app)

    cards = [
        m.value
        for m in app.main.markdown
        if 'class="rp-signal rp-signal--' in m.value
    ]
    assert len(cards) == 2
    model_card, blend_card = cards
    assert "Model Default Probability" in model_card and "Model output" in model_card
    assert "Blended Risk Score" in blend_card and "Policy overlay" in blend_card
    assert "rp-signal--model" in model_card and "rp-signal--blend" in blend_card


# --- Customer name is untrusted text: it must never render as HTML ----------
HOSTILE_NAME = '<img src=x onerror="alert(1)"><b>bold</b>'


def test_customer_name_html_is_escaped_not_rendered():
    """HTML typed into the name is shown as text in the hero and summary cards."""
    app = _new_app()
    _run(app)
    _assess(app, Customer_name=HOSTILE_NAME)

    assert app.exception == []
    assert _assessment_state(app) is not None

    # The two places that print the name: the hero and the submitted-application card.
    hero_blocks = [m.value for m in app.markdown if 'class="rp-hero-name"' in m.value]
    card_blocks = [m.value for m in app.markdown if "submitted application" in m.value]
    assert hero_blocks and card_blocks

    escaped = html_lib.escape(HOSTILE_NAME)
    for block in hero_blocks + card_blocks:
        assert "<img" not in block and "<b>" not in block
        assert escaped in block

    assert "<img src=x" not in _rendered_text(app)


# --- Stale assessments describe the submitted application, not the sidebar ---
def _stale_banner(app: AppTest) -> bool:
    return any("previous" in warning.value for warning in app.warning)


def _hero_name_text(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown if 'class="rp-hero-name"' in m.value)


def _summary_values(app: AppTest) -> str:
    return "\n".join(m.value for m in app.markdown if 'class="rp-kv-value"' in m.value)


def test_summary_keeps_submitted_inputs_while_stale():
    """Editing the sidebar after a run must not rewrite the old result's summary."""
    app = _new_app()
    _run(app)
    _assess(app, Loan_amount=10_000)
    assert app.exception == []
    assert not _stale_banner(app)
    assert "$10,000" in _summary_values(app)

    _field(app, "Loan amount").set_value("30000")
    _run(app)

    assert app.exception == []
    assert _stale_banner(app)
    shown = _summary_values(app)
    assert "$10,000" in shown  # the application that produced the decision
    assert "$30,000" not in shown  # not the unsubmitted sidebar value

    _run_button(app).click()
    _run(app)

    assert not _stale_banner(app)
    assert "$30,000" in _summary_values(app)


def test_changing_customer_name_marks_assessment_stale():
    """The name is part of what an assessment shows, so editing it makes it outdated."""
    app = _new_app()
    _run(app)
    _assess(app, Customer_name="Sara")
    assert not _stale_banner(app)
    assert "Sara" in _hero_name_text(app)

    _field(app, "Customer name").set_value("Noura")
    _run(app)

    assert app.exception == []
    assert _stale_banner(app)
    assert "Sara" in _hero_name_text(app)
    assert "Noura" not in _hero_name_text(app)

    _run_button(app).click()
    _run(app)

    assert not _stale_banner(app)
    assert "Noura" in _hero_name_text(app)


# --- Credit history is reported in whole years ------------------------------
def test_fractional_credit_history_is_blocked():
    """2.5 years is rejected up front instead of being shown truncated as 2."""
    app = _new_app()
    _run(app)
    _field(app, "Credit history length (years)").set_value("2.5")
    _run(app)

    assert app.exception == []
    assert any("whole number" in error.value for error in app.error)
    assert _run_button(app).disabled is True


def test_summary_shows_credit_history_in_whole_years():
    app = _new_app()
    _run(app)
    _field(app, "Credit history length (years)").set_value("2")
    _run_button(app).click()
    _run(app)

    assert app.exception == []
    assert "2 yrs" in _summary_values(app)
