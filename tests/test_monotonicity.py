"""A bigger loan must never lower risk; a higher income must never raise it."""

import numpy as np
import pytest

from src.artifacts import load_pipeline, predict_default_probability

APPLICANT = {
    "person_age": 30,
    "person_income": 60000,
    "person_emp_length": 5,
    "person_home_ownership": "RENT",
    "loan_amnt": 10000,
    "loan_intent": "PERSONAL",
    "cb_person_cred_hist_length": 6,
    "cb_person_default_on_file": "N",
}


@pytest.fixture(scope="module")
def pipeline():
    return load_pipeline()


@pytest.mark.parametrize(
    ("field", "values", "direction"),
    [
        ("loan_amnt", range(1000, 36000, 1000), 1),
        ("person_income", range(20000, 205000, 5000), -1),
    ],
)
def test_probability_moves_in_one_direction(pipeline, field, values, direction):
    probabilities = [
        predict_default_probability(pipeline, {**APPLICANT, field: value})
        for value in values
    ]
    assert np.all(np.diff(probabilities) * direction >= -1e-9)