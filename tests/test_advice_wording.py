"""The advice text may only suggest levers the assessment actually uses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.risk import _DECISION_ADVICE, _DRIVER_ADVICE


def _all_advice_lines() -> list[str]:
    lines = [line for level in _DECISION_ADVICE.values() for line in level]
    return lines + list(_DRIVER_ADVICE.values())


def test_advice_does_not_mention_a_loan_tenor():
    # Tenor is not an input of the model and does not enter the loan-to-income ratio
    # (loan amount / annual income), so advice about it would be unfounded.
    offenders = [line for line in _all_advice_lines() if "tenor" in line.lower()]
    assert offenders == []


def test_loan_to_income_advice_only_names_amount_and_income():
    advice = _DRIVER_ADVICE["LTI"].lower()
    assert "smaller loan amount" in advice
    assert "income" in advice
