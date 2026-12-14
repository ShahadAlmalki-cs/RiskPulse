"""Validate applicant inputs and build a Set C model-ready row.

The model expects the nine raw application-time columns listed in
``config.MODEL_NUMERIC_FEATURES`` / ``MODEL_CATEGORICAL_FEATURES``; all
imputation and encoding is done by the fitted pipeline, so this module only
validates and assembles the raw frame.
"""

from __future__ import annotations

import math
import re
from typing import Mapping

import pandas as pd

from src import config
from src.risk import calculate_loan_percent_income, determine_loan_grade

# The exact raw columns the pipeline was trained on (Set C).
RAW_MODEL_COLUMNS = (*config.MODEL_NUMERIC_FEATURES, *config.MODEL_CATEGORICAL_FEATURES)

# Fields a caller must supply; loan_percent_income is derived, not entered.
REQUIRED_FIELDS = (
    *config.RAW_INPUT_NUMERIC_FIELDS,
    *config.RAW_INPUT_CATEGORICAL_FIELDS,
)

INPUT_LABELS = {
    "person_age": "Age",
    "person_income": "Annual income",
    "person_emp_length": "Employment length (years)",
    "person_home_ownership": "Home ownership",
    "cb_person_cred_hist_length": "Credit history length (years)",
    "cb_person_default_on_file": "Previous default on record",
    "loan_amnt": "Loan amount",
    "loan_intent": "Loan purpose",
}


# Unicode digit variants (Arabic-Indic and Persian) -> ASCII digits.
_DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
# A comma is accepted only as a thousands separator: 12,000 or 1,250,000.50.
_COMMA_GROUPED = re.compile(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
# "60.000" reads as sixty to a Python parser but as sixty thousand to many readers.
_DOT_GROUPED = re.compile(r"[+-]?[1-9]\d{0,2}\.\d{3}")
_FORMAT_HINT = "Write it as 12000 or 12,000, with a dot for decimals (e.g. 5.5)."


def parse_number(raw_text: str, label: str) -> float:
    """Parse a free-text numeric field into a finite float.

    Accepts "12000", "12,000", "12 000", "12000.5" and Arabic-Indic digits (e.g.
    ١٢٠٠٠). A comma is only valid as a thousands separator, and a lone group such
    as "60.000" is refused as ambiguous: guessing would silently change the value
    by a factor of a thousand (or turn 5,5 into 55). Raises ``ValueError`` with a
    message that can be shown to the user.
    """
    cleaned = raw_text.translate(_DIGIT_MAP).strip()
    cleaned = re.sub(r"[ \u00a0\u202f]", "", cleaned)  # spaces, incl. non-breaking
    cleaned = cleaned.replace("٫", ".").replace("٬", ",")  # Arabic decimal / thousands
    if "," in cleaned:
        if not _COMMA_GROUPED.fullmatch(cleaned):
            raise ValueError(f"{label} has an unclear comma. {_FORMAT_HINT}")
        cleaned = cleaned.replace(",", "")
    elif _DOT_GROUPED.fullmatch(cleaned):
        raise ValueError(f"{label} is ambiguous: a dot is read as a decimal point. {_FORMAT_HINT}")
    try:
        number = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"{label} must be a valid number (e.g. 60000).") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _as_finite_float(value: object, field: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{INPUT_LABELS[field]} must be a number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{INPUT_LABELS[field]} must be a finite number.")
    return number


def validate_inputs(values: Mapping[str, object]) -> None:
    """Raise ``ValueError`` when a field is missing, malformed or impossible."""
    missing = [field for field in REQUIRED_FIELDS if field not in values]
    if missing:
        raise ValueError(f"Missing required inputs: {', '.join(missing)}")

    numeric = {
        field: _as_finite_float(values[field], field)
        for field in config.RAW_INPUT_NUMERIC_FIELDS
    }

    if not config.MIN_AGE <= numeric["person_age"] <= config.MAX_AGE:
        raise ValueError(f"Age must be between {config.MIN_AGE} and {config.MAX_AGE}.")
    if numeric["person_income"] <= 0:
        raise ValueError("Annual income must be greater than zero.")
    if not config.MIN_LOAN_AMNT <= numeric["loan_amnt"] <= config.MAX_LOAN_AMNT:
        raise ValueError(
            "Loan amount must be between "
            f"{config.MIN_LOAN_AMNT:,} and {config.MAX_LOAN_AMNT:,}."
        )
    if numeric["person_emp_length"] < 0:
        raise ValueError("Employment length cannot be negative.")
    if numeric["cb_person_cred_hist_length"] < 0:
        raise ValueError("Credit history length cannot be negative.")
    if not numeric["cb_person_cred_hist_length"].is_integer():
        raise ValueError("Credit history length must be a whole number of years.")
    if numeric["person_emp_length"] > config.MAX_EMP_LENGTH:
        raise ValueError(
            f"Employment length cannot exceed {config.MAX_EMP_LENGTH:g} years."
        )
    if numeric["cb_person_cred_hist_length"] > config.MAX_CRED_HIST_LENGTH:
        raise ValueError(
            f"Credit history length cannot exceed {config.MAX_CRED_HIST_LENGTH} years."
        )
    if numeric["person_emp_length"] > numeric["person_age"]:
        raise ValueError("Employment length cannot exceed age.")
    if numeric["cb_person_cred_hist_length"] > numeric["person_age"]:
        raise ValueError("Credit history length cannot exceed age.")

    allowed = {
        "person_home_ownership": config.HOME_OWNERSHIP_OPTIONS,
        "loan_intent": config.LOAN_INTENT_OPTIONS,
        "cb_person_default_on_file": config.DEFAULT_ON_FILE_OPTIONS,
    }
    for field, options in allowed.items():
        if values[field] not in options:
            raise ValueError(
                f"{INPUT_LABELS[field]} must be one of: {', '.join(options)}."
            )


def with_policy_fields(values: Mapping[str, object]) -> dict[str, object]:
    """Add derived LTI and the *policy* loan grade (display only, never a model input)."""
    supplied = tuple(c for c in RAW_MODEL_COLUMNS if c != "loan_percent_income")
    prepared = {field: values[field] for field in supplied}
    loan_to_income = calculate_loan_percent_income(
        float(prepared["loan_amnt"]), float(prepared["person_income"])
    )
    grade, reason = determine_loan_grade(
        loan_to_income, str(prepared["cb_person_default_on_file"])
    )
    prepared["loan_percent_income"] = loan_to_income
    prepared["loan_grade"] = grade
    prepared["loan_grade_reason"] = reason
    return prepared


def build_model_frame(values: Mapping[str, object], schema: dict | None = None) -> pd.DataFrame:
    """One-row raw frame in the exact trained column order."""
    prepared = with_policy_fields(values)
    columns = list(schema["raw_input_columns"]) if schema else list(RAW_MODEL_COLUMNS)
    frame = pd.DataFrame(
        [{column: prepared[column] for column in columns}],
        columns=columns,
    )
    for field in config.MODEL_NUMERIC_FEATURES:
        frame[field] = pd.to_numeric(frame[field], errors="coerce").astype(float)
    for field in config.MODEL_CATEGORICAL_FEATURES:
        frame[field] = frame[field].astype(object)
    return frame


def load_schema(path=config.SCHEMA_PATH) -> dict:
    """Load the persisted feature schema."""
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def assert_schema_compatible(frame: pd.DataFrame, schema: dict) -> None:
    """Fail loudly if the frame does not match the persisted training schema."""
    expected = schema["raw_input_columns"]
    actual = list(frame.columns)
    if actual != expected:
        raise ValueError(
            "Model input schema mismatch. Expected columns "
            f"{expected}, got {actual}."
        )


# Numeric model features that can fall outside the training data, with the label and
# number format used in the warning text (no "$" sign: Streamlit would read two of
# them as a LaTeX formula).
_RANGE_FIELDS = {
    "person_age": ("Age", "{:g}"),
    "person_income": ("Annual income", "{:,.0f}"),
    "person_emp_length": ("Employment length (years)", "{:g}"),
    "loan_amnt": ("Loan amount", "{:,.0f}"),
    "loan_percent_income": ("Loan-to-income", "{:.1%}"),
    "cb_person_cred_hist_length": ("Credit history length (years)", "{:g}"),
}


def training_range_warnings(
    values: Mapping[str, object], schema: dict | None = None
) -> list[str]:
    """Messages for numeric inputs outside the range the model was trained on.

    The inputs are valid (``validate_inputs`` accepts them), but a forest cannot
    learn beyond its training data, so its probability there is an extrapolation.
    Returns an empty list when every value is inside the range, or when the schema
    was written before ``numeric_ranges`` was recorded. Call it after
    ``validate_inputs``.
    """
    schema = schema if schema is not None else load_schema()
    ranges = schema.get("numeric_ranges") or {}
    prepared = with_policy_fields(values)
    messages: list[str] = []
    for field, (label, number_format) in _RANGE_FIELDS.items():
        bounds = ranges.get(field)
        if not bounds:
            continue
        value = float(prepared[field])
        if bounds["min"] <= value <= bounds["max"]:
            continue
        messages.append(
            f"{label}: {number_format.format(value)} is outside the training range "
            f"({number_format.format(bounds['min'])} to {number_format.format(bounds['max'])})."
        )
    return messages


def inputs_fingerprint(values: Mapping[str, object]) -> str:
    """Stable deterministic fingerprint of applicant inputs for stale detection."""
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(values, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
