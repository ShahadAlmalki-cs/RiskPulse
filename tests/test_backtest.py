"""Unit tests for backtest_policy.py on small synthetic data (no model needed)."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backtest_policy import (
    DECISIONS,
    band_table,
    model_only_decisions,
    policy_decisions,
    summary,
)

# Ten applicants: 4 approved (1 defaulted), 2 reviewed (1), 4 declined (3).
DECISION_LABELS = np.array(
    ["Approve"] * 4 + ["Manual review"] * 2 + ["Decline"] * 4
)
DEFAULTED = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1, 0])


def test_band_table_counts_rates_and_defaults_inside():
    table = band_table(DECISION_LABELS, DEFAULTED)

    assert list(table.index) == list(DECISIONS)
    assert table["applicants"].tolist() == [4, 2, 4]
    assert table["share"].tolist() == pytest.approx([0.4, 0.2, 0.4])
    assert table["default_rate"].tolist() == pytest.approx([0.25, 0.5, 0.75])
    assert table["defaults_inside"].tolist() == [1, 1, 3]
    assert table["share_of_defaults"].tolist() == pytest.approx([0.2, 0.2, 0.6])
    # Every observed default lands in exactly one band.
    assert table["defaults_inside"].sum() == DEFAULTED.sum()
    assert table["share_of_defaults"].sum() == pytest.approx(1.0)


def test_band_table_handles_an_empty_band():
    table = band_table(np.array(["Approve"] * 3), np.array([0, 1, 0]))

    assert table.loc["Decline", "applicants"] == 0
    assert math.isnan(table.loc["Decline", "default_rate"])
    assert table.loc["Decline", "share_of_defaults"] == 0.0


def test_summary_reports_missed_and_caught_defaults_and_declined_good_applicants():
    ranking = DEFAULTED + np.linspace(0, 0.1, len(DEFAULTED))  # defaults rank above
    result = summary(DECISION_LABELS, DEFAULTED, ranking)

    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["approve_share"] == pytest.approx(0.4)
    assert result["missed_defaults"] == pytest.approx(1 / 5)  # 1 of 5 defaults approved
    assert result["caught_defaults"] == pytest.approx(3 / 5)  # 3 of 5 defaults declined
    assert result["good_declined"] == pytest.approx(1 / 5)  # 1 of 5 non-defaults declined


def test_policy_decisions_use_the_production_policy():
    applicants = pd.DataFrame(
        {
            "person_income": [60_000, 50_000, 30_000],
            "loan_amnt": [10_000, 10_000, 200_000],
            "cb_person_default_on_file": ["N", "Y", "Y"],
        }
    )
    scores, decisions = policy_decisions(np.array([0.02, 0.13, 0.96]), applicants)

    assert decisions.tolist() == ["Approve", "Manual review", "Decline"]
    # Model probability + 10-point prior-default premium for the second applicant,
    # and the score is capped at 100% for the third.
    assert scores.tolist() == pytest.approx([0.02, 0.23, 1.0])


def test_model_only_decisions_use_the_same_bands_on_the_probability():
    probabilities = np.array([0.01, 0.1499, 0.15, 0.35, 0.3501, 0.99])
    assert model_only_decisions(probabilities).tolist() == [
        "Approve",
        "Approve",
        "Manual review",
        "Manual review",
        "Decline",
        "Decline",
    ]
