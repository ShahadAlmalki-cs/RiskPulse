"""Central configuration for RiskPulse.

Every path is resolved from the project root so the app behaves the same no
matter which directory ``streamlit run`` is launched from.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Directories -----------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_DATASET_PATH = DATA_DIR / "credit_risk_dataset.csv"
REFERENCE_DATASET_PATH = DATA_DIR / "reference_profiles.csv"
# The portfolio view only needs the loan-to-income of past applicants, so the
# reference file keeps nothing else (no pricing columns, no outcome).
REFERENCE_COLUMNS = ("loan_percent_income",)
PIPELINE_PATH = MODELS_DIR / "risk_pipeline.pkl"
SCHEMA_PATH = MODELS_DIR / "feature_schema.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

# --- Model training --------------------------------------------------------
TARGET_COLUMN = "loan_status"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# RandomForest settings. A fully grown forest (max_depth=None, min_samples_leaf=1)
# memorised the training set (train AUC 1.0) and pickled to 55 MB. These two values
# were chosen by tune_model.py (5-fold CV on the training split, see
# models/tuning_results.json) as the smallest model within one standard error of the
# best cross-validated PR-AUC.
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 12
RF_MIN_SAMPLES_LEAF = 5

# Gradient boosting (the served model).
GB_LEARNING_RATE = 0.05
GB_MAX_ITER = 300
# +1: a higher value never lowers the risk. -1: a higher value never raises it.
MONOTONIC_CONSTRAINTS = {
    "loan_amnt": 1,
    "loan_percent_income": 1,
    "person_income": -1,
}

# --- Set C feature schema --------------------------------------------------
# Pre-pricing, pre-approval credit risk assessment.
#
# Deliberately excluded:
#   loan_grade    -- post-decision pricing label assigned by the lender;
#                    98% predictable from loan_int_rate (not an applicant input).
#   loan_int_rate -- set by the lender at pricing, after the assessment
#                    this product models. Excluding it keeps the model valid
#                    for a decision made before any rate is quoted.
#   loan_status   -- the target; never a predictor.
MODEL_NUMERIC_FEATURES = (
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_percent_income",
    "cb_person_cred_hist_length",
)
MODEL_CATEGORICAL_FEATURES = (
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
)
MODEL_EXCLUDED_FEATURES = ("loan_grade", "loan_int_rate", TARGET_COLUMN)

# Raw application inputs the UI collects (subset of the numeric features;
# loan_percent_income is derived, not entered).
RAW_INPUT_NUMERIC_FIELDS = (
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "cb_person_cred_hist_length",
)
RAW_INPUT_CATEGORICAL_FIELDS = (
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
)

# --- Risk score ------------------------------------------------------------
# score = model probability + two explicit policy premiums (capped at 100%).
# LTI and prior default already enter the model as features, so the premiums are
# small guardrails on top of it, not a second full estimate: re-weighting them
# heavily would count the same evidence twice. The values below are policy
# choices, not statistically optimised, and are documented as such in the README.
MODEL_WEIGHT = 1.00  # the model probability enters the score as is
LTI_WEIGHT = 0.10  # largest premium (score points) for a very high loan-to-income
HISTORY_WEIGHT = 0.10  # premium (score points) for a recorded prior default

# The LTI premium is zero up to LTI_PREMIUM_START and reaches its maximum at
# LTI_PREMIUM_FULL, rising linearly in between. In the training data default
# rates jump at roughly 30% LTI, and the model already captures that jump.
LTI_PREMIUM_START = 0.30
LTI_PREMIUM_FULL = 0.60
# Keep model probabilities away from absolute certainty before blending.
MODEL_PROBABILITY_MIN = 0.02
MODEL_PROBABILITY_MAX = 0.98
# Only a recorded prior default pushes the history signal.
PRIOR_DEFAULT_FLAG = "Y"

# --- Decision policy -------------------------------------------------------
LOW_RISK_MAX = 0.15  # score < 15%        -> approve
MEDIUM_RISK_MAX = 0.35  # 15% <= score <= 35% -> manual review
# Above MEDIUM_RISK_MAX -> decline / route to collections-grade terms.

# --- Policy loan grades ----------------------------------------------------
LOAN_GRADES = ("A", "B", "C", "D", "E")
DEFAULT_LOAN_GRADE = "E"

# Grade thresholds on the loan-to-income ratio, applied in order.
GRADE_THRESHOLDS = (
    (0.15, "A"),
    (0.30, "B"),
    (0.40, "C"),
    (0.50, "D"),
)

# --- Input domains offered in the UI --------------------------------------
HOME_OWNERSHIP_OPTIONS = ("RENT", "MORTGAGE", "OWN", "OTHER")
LOAN_INTENT_OPTIONS = (
    "PERSONAL",
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "HOMEIMPROVEMENT",
    "DEBTCONSOLIDATION",
)
DEFAULT_ON_FILE_OPTIONS = ("N", "Y")

# --- Validation domain bounds ----------------------------------------------
MIN_AGE = 18
MAX_AGE = 100
MAX_EMP_LENGTH = 60.0
MAX_CRED_HIST_LENGTH = 80
MIN_LOAN_AMNT = 500
MAX_LOAN_AMNT = 1_000_000