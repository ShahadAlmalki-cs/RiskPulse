"""Risk calculations, risk blending and decision advice.

Everything here is pure math: no Streamlit, no model. That keeps the policy
easy to unit-test and reusable outside the UI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src import config

# Weights in the order they appear in the contribution chart.
WEIGHTS: dict[str, float] = {
    "Model": config.MODEL_WEIGHT,
    "LTI": config.LTI_WEIGHT,
    "History": config.HISTORY_WEIGHT,
}

SIGNAL_LABELS = {
    "Model": "Model probability",
    "LTI": "Loan-to-income",
    "History": "Prior default",
}

RISK_LEVELS = ("Low", "Medium", "High")


# --- Input ratios ----------------------------------------------------------
def calculate_loan_percent_income(loan_amount: float, annual_income: float) -> float:
    """Return the loan-to-income ratio and reject impossible inputs."""
    if annual_income <= 0:
        raise ValueError("Annual income must be greater than zero.")
    if loan_amount < 0:
        raise ValueError("Loan amount cannot be negative.")
    return loan_amount / annual_income


def determine_loan_grade(
    loan_to_income: float, previous_default: str
) -> tuple[str, str]:
    """Assign a policy grade from the loan-to-income ratio and default history."""
    if previous_default == config.PRIOR_DEFAULT_FLAG:
        return config.DEFAULT_LOAN_GRADE, (
            "Grade E: a prior default is on record."
        )
    for threshold, grade in config.GRADE_THRESHOLDS:
        if loan_to_income <= threshold:
            return grade, (
                f"Grade {grade}: loan-to-income is at most {threshold:.0%} "
                "and there is no prior default."
            )
    return config.DEFAULT_LOAN_GRADE, (
        f"Grade {config.DEFAULT_LOAN_GRADE}: loan-to-income exceeds "
        f"{config.GRADE_THRESHOLDS[-1][0]:.0%}."
    )


# --- Model outputs ---------------------------------------------------------
def correct_model_probability(model_probability: float) -> float:
    """Keep the model probability inside the [2%, 98%] guardrail."""
    if not math.isfinite(model_probability) or not 0.0 <= model_probability <= 1.0:
        raise ValueError("Model probability must be a finite value between 0 and 1.")
    return min(
        max(model_probability, config.MODEL_PROBABILITY_MIN),
        config.MODEL_PROBABILITY_MAX,
    )


def calculate_model_confidence(default_probability: float) -> float:
    """Separation between the model's two class probabilities: |2p - 1|.

    This is a monotone transform of the probability itself, NOT an independent
    uncertainty measure. It is displayed as "model margin" so it is not
    mistaken for confidence about the direction of the decision.
    """
    return abs(default_probability - (1.0 - default_probability))


def lti_risk(loan_to_income: float) -> float:
    """Map loan-to-income to a 0-1 premium level.

    Zero up to ``LTI_PREMIUM_START`` (30%), one from ``LTI_PREMIUM_FULL`` (60%),
    linear in between, so the score changes continuously with the inputs.
    Ordinary ratios therefore add nothing: the model already prices them.
    """
    span = config.LTI_PREMIUM_FULL - config.LTI_PREMIUM_START
    level = (loan_to_income - config.LTI_PREMIUM_START) / span
    return min(max(level, 0.0), 1.0)


def history_risk(previous_default: str) -> float:
    """1.0 when a prior default exists on file, otherwise 0.0."""
    return 1.0 if previous_default == config.PRIOR_DEFAULT_FLAG else 0.0


# --- Blending --------------------------------------------------------------
# The score is the model probability plus two explicit policy premiums (a high
# loan-to-income and a recorded prior default), capped at 100%. It is a POLICY
# OVERLAY, not a model output. LTI and prior default already enter the model as
# features, so the premiums are deliberately small: they keep the policy
# emphasis visible and auditable without counting the same evidence twice.
# The 15%/35% decision bands are policy choices, not optimised thresholds.
# See README "Decision policy" for the documented limitations.
@dataclass(frozen=True)
class Contribution:
    """One weighted risk signal inside the blended score."""

    signal: str
    weight: float
    value: float  # the signal's own 0-1 risk
    points: float  # weight * value, i.e. contribution to the final score

    @property
    def label(self) -> str:
        return SIGNAL_LABELS[self.signal]


@dataclass(frozen=True)
class RiskAssessment:
    """Everything the dashboard needs to describe one applicant."""

    model_probability: float  # clipped model probability
    raw_model_probability: float
    model_confidence: float
    loan_to_income: float
    loan_grade: str
    loan_grade_reason: str
    contributions: list[Contribution] = field(default_factory=list)

    @property
    def score(self) -> float:
        """Sum of the contributions, capped at 100%."""
        return min(1.0, sum(item.points for item in self.contributions))

    @property
    def level(self) -> str:
        return classify_risk(self.score)

    @property
    def decision(self) -> str:
        return DECISION_BY_LEVEL[self.level]


def blend_signals(
    model_probability: float,
    loan_to_income: float,
    previous_default: str,
) -> list[Contribution]:
    """Split the score into the model probability and the two policy premiums."""
    signals = {
        "Model": (model_probability, WEIGHTS["Model"]),
        "LTI": (lti_risk(loan_to_income), WEIGHTS["LTI"]),
        "History": (history_risk(previous_default), WEIGHTS["History"]),
    }
    return [
        Contribution(signal=name, weight=weight, value=value, points=weight * value)
        for name, (value, weight) in signals.items()
    ]





def classify_risk(score: float) -> str:
    """Bucket a blended score into the policy risk levels."""
    if score < config.LOW_RISK_MAX:
        return "Low"
    if score <= config.MEDIUM_RISK_MAX:
        return "Medium"
    return "High"


DECISION_BY_LEVEL = {
    "Low": "Approve",
    "Medium": "Manual review",
    "High": "Decline",
}


# --- Recommendations -------------------------------------------------------
_DECISION_ADVICE = {
    "Low": [
        "Proceed with the standard credit decision and document the approval.",
        "Offer the requested repayment schedule; no additional conditions.",
        "Re-run the assessment if the loan amount or income changes.",
    ],
    "Medium": [
        "Route the file to a credit analyst before any commitment is made.",
        "Request proof of income (payslips or bank statements) for the last 3 months.",
        "Consider a smaller loan amount to lower the loan-to-income (LTI) ratio.",
        "A guarantor or a higher first instalment can offset the risk.",
    ],
    "High": [
        "Decline the request as submitted, or offer a reduced alternative.",
        "Reduce exposure: a smaller loan amount lowers the loan-to-income (LTI) ratio.",
        "Require full documentation and a co-signer before reconsidering.",
        "If BNPL is the use case, limit the applicant to low-value instalments.",
    ],
}

_DRIVER_ADVICE = {
    "LTI": "The loan is large relative to income; a smaller loan amount, or "
    "documented higher income, lowers this signal.",
    "History": "A recorded prior default contributes to the score; settlement "
    "history and a co-signer are the available mitigants.",
    "Model": "The application profile resembles historical defaults; review "
    "income, employment length and credit history.",
}


def build_advice(assessment: RiskAssessment) -> list[str]:
    """Return automatic next steps for the decision plus the top risk driver."""
    advice = list(_DECISION_ADVICE[assessment.level])
    top_driver = max(assessment.contributions, key=lambda item: item.points)
    if top_driver.points > 0:
        advice.append(f"Top driver: {_DRIVER_ADVICE[top_driver.signal]}")
    return advice
