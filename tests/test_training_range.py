"""Inputs outside the training range are accepted but flagged (not blocked)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import train_test_split

from src import config
from src.data_prep import clean_data, load_raw_data, split_features_target
from src.features import load_schema, training_range_warnings, validate_inputs

BASE_INPUT = {
    "person_age": 30,
    "person_income": 60_000,
    "person_emp_length": 5.0,
    "person_home_ownership": "RENT",
    "cb_person_cred_hist_length": 5,
    "cb_person_default_on_file": "N",
    "loan_amnt": 10_000,
    "loan_intent": "PERSONAL",
}


def _warnings(**changes) -> list[str]:
    values = {**BASE_INPUT, **changes}
    validate_inputs(values)  # the inputs stay valid: they are flagged, not rejected
    return training_range_warnings(values)


def test_schema_records_the_training_ranges():
    ranges = load_schema()["numeric_ranges"]
    assert set(ranges) == set(config.MODEL_NUMERIC_FEATURES)

    features, target = split_features_target(clean_data(load_raw_data()))
    train_x, _, _, _ = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target,
    )
    for column, bounds in ranges.items():
        assert bounds["min"] <= bounds["max"]
        assert bounds["min"] == float(train_x[column].min()), column
        assert bounds["max"] == float(train_x[column].max()), column


def test_a_typical_application_gets_no_warning():
    assert _warnings() == []


def test_values_at_the_edge_of_the_range_get_no_warning():
    ranges = load_schema()["numeric_ranges"]
    assert _warnings(loan_amnt=ranges["loan_amnt"]["max"], person_income=500_000) == []
    assert _warnings(person_age=ranges["person_age"]["min"], person_emp_length=0) == []


def test_loan_above_the_training_maximum_is_flagged():
    messages = _warnings(loan_amnt=1_000_000, person_income=5_000_000)
    assert any(m.startswith("Loan amount: 1,000,000") for m in messages)


def test_age_and_credit_history_below_the_training_minimum_are_flagged():
    messages = _warnings(person_age=18, person_emp_length=0, cb_person_cred_hist_length=0)
    assert any(m.startswith("Age: 18") for m in messages)
    assert any(m.startswith("Credit history length (years): 0") for m in messages)


def test_a_loan_to_income_beyond_the_data_is_flagged():
    messages = _warnings(person_income=20_000, loan_amnt=100_000)
    assert any(m.startswith("Loan-to-income:") for m in messages)


def test_every_message_states_the_allowed_range():
    for message in _warnings(person_age=100, person_emp_length=60, cb_person_cred_hist_length=80):
        assert "outside the training range (" in message and " to " in message


def test_a_schema_without_ranges_gives_no_warning():
    # Schemas written before ``numeric_ranges`` existed must not break the app.
    assert training_range_warnings(BASE_INPUT, schema={}) == []
