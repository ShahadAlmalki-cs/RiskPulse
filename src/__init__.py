"""Shared building blocks for RiskPulse.

Modules
-------
``config``
    Project paths, risk weights and policy thresholds.
``risk``
    Pure risk math: loan-to-income, policy grade, blend and advice.
``features``
    Parsing, validation and transformation of applicant inputs into model features,
    plus warnings for inputs outside the training range.
``artifacts``
    Loaders for the trained pipeline, the evaluation metrics and the reference
    profiles, and the library-version check that guards the saved model.
"""

from src.config import LTI_WEIGHT, MODEL_WEIGHT

__all__ = ["LTI_WEIGHT", "MODEL_WEIGHT"]
