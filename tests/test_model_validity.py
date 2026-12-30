"""Essential validity tests for the Set C model and application logic."""

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.artifacts import (
    load_metrics,
    load_pipeline,
    load_reference_profiles,
    predict_default_probability,
)
from src.data_prep import clean_data, load_raw_data, split_features_target
from src.features import (
    RAW_MODEL_COLUMNS,
    assert_schema_compatible,
    build_model_frame,
    inputs_fingerprint,
    load_schema,
    validate_inputs,
)
from src.risk import (
    RiskAssessment,
    build_advice,
    blend_signals,
    classify_risk,
    determine_loan_grade,
    lti_risk,
)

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


@pytest.fixture(scope="module")
def pipeline():
    return load_pipeline()


@pytest.fixture(scope="module")
def schema():
    return load_schema()


# --- Schema -----------------------------------------------------------------
def test_schema_excludes_post_pricing_features(pipeline, schema):
    """T3/T2: no loan_grade or loan_int_rate anywhere in the model path."""
    excluded = {"loan_grade", "loan_int_rate", "loan_status"}
    for name in schema["raw_input_columns"]:
        assert name not in excluded
    for name in schema["encoded_feature_names"]:
        assert not any(name.startswith(f"{col}_") for col in excluded)
    assert pipeline.named_steps["model"].n_features_in_ == 18


def test_feature_order_matches_schema(pipeline, schema):
    """T1/T2: the frame sent to the pipeline is in training order."""
    frame = build_model_frame(BASE_INPUT, schema=schema)
    assert list(frame.columns) == schema["raw_input_columns"]


def test_schema_compatible_guard(schema):
    frame = build_model_frame(BASE_INPUT, schema=schema)
    assert_schema_compatible(frame, schema)  # no raise
    shuffled = frame[schema["raw_input_columns"][::-1]]
    with pytest.raises(ValueError, match="schema mismatch"):
        assert_schema_compatible(shuffled, schema)


# --- Data preparation -------------------------------------------------------
def test_recomputed_lti():
    """T4: loan_percent_income = loan_amnt / person_income."""
    df = clean_data(load_raw_data())
    recomputed = df["loan_amnt"] / df["person_income"]
    assert (df["loan_percent_income"] - recomputed).abs().max() < 1e-12


def test_zero_income_rejected_by_policy_math():
    from src.risk import calculate_loan_percent_income

    with pytest.raises(ValueError):
        calculate_loan_percent_income(10_000, 0)


def test_duplicates_removed():
    df = clean_data(load_raw_data())
    assert df.duplicated().sum() == 0


def test_target_only_in_split():
    X, y = split_features_target(clean_data(load_raw_data()))
    assert config.TARGET_COLUMN not in X.columns
    assert y.name == config.TARGET_COLUMN
    assert set(X.columns) == set(RAW_MODEL_COLUMNS)


# --- Input validation -------------------------------------------------------
def test_zero_loan_rejected():
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "loan_amnt": 0})


def test_nan_and_non_numeric_rejected():
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_income": float("nan")})
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_income": float("inf")})
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_income": "not a number"})
    # A numeric string coerces cleanly and is accepted (documented behaviour).
    validate_inputs({**BASE_INPUT, "person_income": "60000"})


def test_impossible_lengths_rejected():
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_age": 20, "person_emp_length": 50.0})
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_age": 20, "cb_person_cred_hist_length": 40})


@pytest.mark.parametrize(
    "loan_amnt", [0, -1, config.MIN_LOAN_AMNT - 1, config.MAX_LOAN_AMNT + 1, 5_000_000]
)
def test_loan_amount_outside_bounds_rejected(loan_amnt):
    with pytest.raises(ValueError, match="Loan amount must be between"):
        validate_inputs({**BASE_INPUT, "loan_amnt": loan_amnt})


@pytest.mark.parametrize("loan_amnt", [config.MIN_LOAN_AMNT, config.MAX_LOAN_AMNT])
def test_loan_amount_bounds_are_inclusive(loan_amnt):
    validate_inputs({**BASE_INPUT, "loan_amnt": loan_amnt})


def test_employment_length_above_max_rejected():
    values = {**BASE_INPUT, "person_age": config.MAX_AGE}
    with pytest.raises(ValueError, match="Employment length cannot exceed 60"):
        validate_inputs({**values, "person_emp_length": config.MAX_EMP_LENGTH + 1})
    validate_inputs({**values, "person_emp_length": config.MAX_EMP_LENGTH})


def test_credit_history_above_max_rejected():
    values = {**BASE_INPUT, "person_age": config.MAX_AGE}
    with pytest.raises(ValueError, match="Credit history length cannot exceed 80"):
        validate_inputs(
            {**values, "cb_person_cred_hist_length": config.MAX_CRED_HIST_LENGTH + 1}
        )
    validate_inputs(
        {**values, "cb_person_cred_hist_length": config.MAX_CRED_HIST_LENGTH}
    )


@pytest.mark.parametrize("years", [0.5, 2.5, 4.0001])
def test_credit_history_must_be_whole_years(years):
    with pytest.raises(ValueError, match="Credit history length must be a whole number"):
        validate_inputs({**BASE_INPUT, "cb_person_cred_hist_length": years})


@pytest.mark.parametrize("years", [0, 2, 2.0, 30])
def test_credit_history_whole_years_accepted(years):
    validate_inputs({**BASE_INPUT, "cb_person_cred_hist_length": years})


def test_unknown_category_rejected_before_predict():
    with pytest.raises(ValueError):
        validate_inputs({**BASE_INPUT, "person_home_ownership": "SQUATTER"})


# --- Pipeline behaviour -----------------------------------------------------
def test_prediction_probability_valid(pipeline):
    """T7: output is a finite probability in [0, 1]."""
    p = predict_default_probability(pipeline, BASE_INPUT)
    assert math.isfinite(p)
    assert 0.0 <= p <= 1.0


def test_missing_numeric_is_imputed_not_fatal(pipeline):
    """T6: the pipeline imputes missing numerics (median, fitted on train)."""
    values = {**BASE_INPUT, "person_emp_length": float("nan")}
    p = predict_default_probability(pipeline, values)
    assert math.isfinite(p)


def test_unknown_category_at_transform_raises(pipeline):
    """T5: the encoder rejects unknown categories explicitly."""
    values = {**BASE_INPUT, "loan_intent": "SPACE_TRAVEL"}
    with pytest.raises(ValueError):
        predict_default_probability(pipeline, values)


def test_fabricated_grade_regression(pipeline, schema):
    """T4: changing policy-grade drivers must not change the model input."""
    base = build_model_frame(BASE_INPUT, schema=schema)
    changed = build_model_frame(
        {**BASE_INPUT, "cb_person_default_on_file": "Y"}, schema=schema
    )
    # Only the default_on_file column differs; no grade column exists to move.
    diffs = [
        c for c in base.columns
        if not base[c].equals(changed[c])
    ]
    assert diffs == ["cb_person_default_on_file"]
    assert not any(c.startswith("loan_grade_") for c in diffs)


# --- Artifact / metrics -----------------------------------------------------
def test_metrics_describe_actual_model(schema):
    m = load_metrics()
    assert m["feature_names"] == schema["raw_input_columns"]
    # Never accuracy alone: all supporting metrics must be present.
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc",
                "pr_auc", "brier", "default_recall", "confusion_matrix"):
        assert key in m, f"missing metric: {key}"


def test_saved_metrics_are_internally_consistent():
    """metrics.json must agree with its own confusion matrix and split sizes."""
    m = load_metrics()
    cm = m["confusion_matrix"]
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]

    assert tn + fp + fn + tp == m["n_test"]
    assert m["accuracy"] == pytest.approx((tn + tp) / m["n_test"], abs=1e-4)
    assert m["precision"] == pytest.approx(tp / (tp + fp), abs=1e-4)
    assert m["recall"] == pytest.approx(tp / (tp + fn), abs=1e-4)
    assert m["default_recall"] == pytest.approx(m["recall"], abs=1e-4)
    assert m["test_default_rate"] == pytest.approx((tp + fn) / m["n_test"], abs=1e-4)
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"):
        assert 0.0 <= m[key] <= 1.0, f"{key} outside [0, 1]"
    # A model that cannot rank defaults better than chance is not usable.
    assert m["roc_auc"] > 0.5


def test_threshold_report_matches_headline_metrics_at_the_default_cutoff():
    m = load_metrics()
    assert m["decision_threshold"] == 0.5
    row = next(r for r in m["threshold_report"] if r["threshold"] == m["decision_threshold"])
    for key in ("precision", "recall", "f1", "accuracy"):
        assert row[key] == pytest.approx(m[key], abs=1e-4), key
    cm = m["confusion_matrix"]
    assert (row["tn"], row["fp"], row["fn"], row["tp"]) == (cm["tn"], cm["fp"], cm["fn"], cm["tp"])


def test_threshold_report_is_consistent_and_covers_the_policy_band_edges():
    m = load_metrics()
    rows = m["threshold_report"]
    thresholds = [r["threshold"] for r in rows]
    assert thresholds == sorted(thresholds)
    assert {config.LOW_RISK_MAX, config.MEDIUM_RISK_MAX} <= set(thresholds)

    total_defaults = m["confusion_matrix"]["tp"] + m["confusion_matrix"]["fn"]
    for r in rows:
        assert r["tn"] + r["fp"] + r["fn"] + r["tp"] == m["n_test"]
        assert r["tp"] + r["fn"] == total_defaults  # the defaults never change
        assert r["precision"] == pytest.approx(r["tp"] / (r["tp"] + r["fp"]), abs=1e-4)
        assert r["recall"] == pytest.approx(r["tp"] / total_defaults, abs=1e-4)
        assert r["flagged_share"] == pytest.approx((r["tp"] + r["fp"]) / m["n_test"], abs=1e-4)
    # Raising the cut-off flags fewer applicants and can only lose defaults.
    recalls = [r["recall"] for r in rows]
    flagged = [r["flagged_share"] for r in rows]
    assert recalls == sorted(recalls, reverse=True)
    assert flagged == sorted(flagged, reverse=True)


def test_precision_recall_curve_in_metrics_is_well_formed():
    curve = load_metrics()["precision_recall_curve"]
    assert len(curve["threshold"]) == len(curve["precision"]) == len(curve["recall"]) > 10
    assert curve["threshold"] == sorted(curve["threshold"])
    assert all(0.0 <= v <= 1.0 for v in curve["precision"] + curve["recall"])
    assert curve["recall"] == sorted(curve["recall"], reverse=True)


def test_threshold_report_on_a_tiny_example():
    import numpy as np

    from train_model import precision_recall_points, threshold_report

    y = pd.Series([0, 0, 1, 1])
    proba = np.array([0.1, 0.4, 0.35, 0.8])
    strict, lenient = threshold_report(y, proba, thresholds=(0.5, 0.3))

    # 0.5 flags only the 0.8 applicant: one default caught, one missed.
    assert (strict["tp"], strict["fp"], strict["fn"], strict["tn"]) == (1, 0, 1, 2)
    assert strict["precision"] == 1.0 and strict["recall"] == 0.5
    assert strict["f1"] == pytest.approx(2 / 3, abs=1e-4)
    assert strict["flagged_share"] == 0.25
    # 0.3 flags three: both defaults caught, one good applicant flagged.
    assert (lenient["tp"], lenient["fp"], lenient["fn"], lenient["tn"]) == (2, 1, 0, 1)
    assert lenient["recall"] == 1.0 and lenient["precision"] == pytest.approx(2 / 3, abs=1e-4)

    curve = precision_recall_points(y, proba)
    assert len(curve["threshold"]) == len(curve["precision"]) == len(curve["recall"])


# --- Repository hygiene -------------------------------------------------------
def test_reference_profiles_hold_only_what_the_portfolio_view_needs():
    reference = pd.read_csv(config.REFERENCE_DATASET_PATH)
    assert list(reference.columns) == list(config.REFERENCE_COLUMNS) == ["loan_percent_income"]

    # Same applicants the model was built from, same loan-to-income values.
    cleaned = clean_data(load_raw_data())
    assert len(reference) == len(cleaned)
    pd.testing.assert_series_equal(
        reference["loan_percent_income"],
        cleaned["loan_percent_income"].reset_index(drop=True),
        check_names=False,
    )
    assert load_reference_profiles().columns.tolist() == ["loan_percent_income"]


def test_write_reference_profiles_drops_pricing_and_outcome_columns(tmp_path):
    from src.data_prep import write_reference_profiles

    out = tmp_path / "profiles.csv"
    write_reference_profiles(clean_data(load_raw_data()), path=out)
    written = pd.read_csv(out)
    assert list(written.columns) == ["loan_percent_income"]
    for leaked in ("loan_grade", "loan_int_rate", "loan_status"):
        assert leaked not in written.columns


def test_retired_artifacts_are_gone_and_kept_out_of_git():
    root = config.PROJECT_ROOT
    assert not (root / "data" / "clean_credit_risk.csv").exists()
    assert not (root / "models" / "backup_pre_setc").exists()

    ignored = {
        line.strip()
        for line in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }
    # Local agent tooling links point outside the repository and must not be tracked.
    assert {".agents/", ".claude/", "models/backup_*/", "data/clean_credit_risk.csv"} <= ignored


# --- Library versions -------------------------------------------------------
RECORDED = {"scikit-learn": "1.9.1", "pandas": "3.0.6", "numpy": "2.5.4", "joblib": "1.6.0"}


def test_installed_libraries_match_the_versions_the_model_was_saved_with(schema):
    from src.artifacts import installed_versions, recorded_versions, verify_library_versions

    recorded = recorded_versions(schema)
    assert set(recorded) == {"scikit-learn", "pandas", "numpy", "joblib"}
    # Raises if scikit-learn / numpy differ; returns notes for pandas / joblib only.
    assert verify_library_versions(recorded, installed_versions()) == []


def test_requirements_pin_the_versions_recorded_in_the_schema(schema):
    from src.artifacts import CRITICAL_PACKAGES

    pins = {}
    for line in (config.PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = line.split("==")
            pins[name.strip().lower()] = version.strip()

    assert set(CRITICAL_PACKAGES) <= set(pins), "every critical library must be pinned with =="
    for name in CRITICAL_PACKAGES:
        assert pins[name] == schema["library_versions"][name], name


def test_matching_versions_pass_without_notes():
    from src.artifacts import verify_library_versions

    assert verify_library_versions(RECORDED, dict(RECORDED)) == []


def test_a_different_scikit_learn_is_rejected_even_for_a_patch_release():
    from src.artifacts import ArtifactVersionError, verify_library_versions

    with pytest.raises(ArtifactVersionError, match="scikit-learn: model saved with 1.9.1, installed 1.9.2"):
        verify_library_versions(RECORDED, {**RECORDED, "scikit-learn": "1.9.2"})


def test_numpy_of_another_major_version_is_rejected_but_a_minor_difference_is_not():
    from src.artifacts import ArtifactVersionError, verify_library_versions

    with pytest.raises(ArtifactVersionError, match="numpy"):
        verify_library_versions(RECORDED, {**RECORDED, "numpy": "1.26.4"})
    notes = verify_library_versions(RECORDED, {**RECORDED, "numpy": "2.6.0"})
    assert notes == ["numpy: model saved with 2.5.4, installed 2.6.0"]


def test_pandas_and_joblib_differences_only_produce_notes():
    from src.artifacts import verify_library_versions

    notes = verify_library_versions(
        RECORDED, {**RECORDED, "pandas": "3.1.0", "joblib": "1.7.0"}
    )
    assert len(notes) == 2 and any("pandas" in n for n in notes) and any("joblib" in n for n in notes)


def test_a_missing_critical_library_is_rejected():
    from src.artifacts import ArtifactVersionError, verify_library_versions

    with pytest.raises(ArtifactVersionError, match="not installed"):
        verify_library_versions(RECORDED, {**RECORDED, "scikit-learn": "not installed"})


def test_older_schemas_that_only_recorded_scikit_learn_are_still_checked():
    from src.artifacts import ArtifactVersionError, recorded_versions, verify_library_versions

    legacy = {"sklearn_version": "1.9.1"}
    assert recorded_versions(legacy) == {"scikit-learn": "1.9.1"}
    verify_library_versions(recorded_versions(legacy), {**RECORDED})
    with pytest.raises(ArtifactVersionError):
        verify_library_versions(recorded_versions(legacy), {**RECORDED, "scikit-learn": "1.8.0"})


def test_load_pipeline_checks_versions_before_opening_the_pickle(tmp_path):
    from src.artifacts import ArtifactVersionError
    import src.artifacts as artifacts

    # A path that does not exist: if the version check ran first, it would raise
    # ArtifactVersionError instead of FileNotFoundError when the versions differ.
    real = artifacts.installed_versions
    artifacts.installed_versions = lambda: {**real(), "scikit-learn": "0.0.1"}
    try:
        with pytest.raises(ArtifactVersionError):
            artifacts.load_pipeline(tmp_path / "missing.pkl")
    finally:
        artifacts.installed_versions = real
    # With matching versions the same call reaches joblib and reports the missing file.
    with pytest.raises(FileNotFoundError):
        artifacts.load_pipeline(tmp_path / "missing.pkl")


# --- Served model settings --------------------------------------------------
def test_saved_pipeline_uses_the_configured_boosting_settings():
    model = load_pipeline().named_steps["model"]
    assert model.learning_rate == config.GB_LEARNING_RATE
    assert model.max_leaf_nodes == config.GB_MAX_LEAF_NODES
    assert model.max_iter == config.GB_MAX_ITER
    assert sorted(model.monotonic_cst)[0] == -1  # constraints are switched on
    assert sum(value != 0 for value in model.monotonic_cst) == len(
        config.MONOTONIC_CONSTRAINTS
    )


def test_configured_settings_are_the_tuned_choice():
    import json

    from tune_model import GRID_LEARNING_RATE, GRID_MAX_LEAF_NODES, choose_configuration

    tuning = json.loads((config.MODELS_DIR / "tuning_results.json").read_text(encoding="utf-8"))
    assert len(tuning["results"]) == len(GRID_LEARNING_RATE) * len(GRID_MAX_LEAF_NODES)
    assert tuning["chosen"] == {
        "learning_rate": config.GB_LEARNING_RATE,
        "max_leaf_nodes": config.GB_MAX_LEAF_NODES,
    }
    # The recorded choice follows from the recorded results and the selection rule.
    rule = choose_configuration(tuning["results"], folds=tuning["folds"])
    assert (rule["learning_rate"], rule["max_leaf_nodes"]) == (
        config.GB_LEARNING_RATE,
        config.GB_MAX_LEAF_NODES,
    )


def test_choose_configuration_takes_the_smallest_model_within_one_standard_error():
    from tune_model import choose_configuration

    def entry(pr_auc, size_mb):
        return {"cv_pr_auc": pr_auc, "cv_pr_auc_std": 0.0036, "size_mb": size_mb}

    results = [
        entry(0.7775, 21.9),  # best PR-AUC, but large
        entry(0.7763, 8.0),   # within one standard error (0.0036 / sqrt(5) = 0.0016)
        entry(0.7745, 6.2),   # smaller, but outside one standard error
        entry(0.7680, 54.8),  # the original fully grown forest
    ]
    assert choose_configuration(results)["size_mb"] == 8.0


def test_saved_pipeline_is_compact():
    assert config.PIPELINE_PATH.stat().st_size < 25_000_000  # was 55 MB when fully grown


def test_model_does_not_memorise_the_training_set():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X, y = split_features_target(clean_data(load_raw_data()))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )
    pipeline = load_pipeline()
    train_auc = roc_auc_score(y_train, pipeline.predict_proba(X_train)[:, 1])
    test_auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])

    assert train_auc < 0.97  # a fully grown forest scored 1.000
    assert test_auc == pytest.approx(load_metrics()["roc_auc"], abs=1e-4)
    assert train_auc - test_auc < 0.10


# --- Risk score / decision logic -------------------------------------------
def test_score_is_model_probability_plus_small_premiums():
    contributions = {c.signal: c for c in blend_signals(0.5, 0.5, "N")}
    assert set(contributions) == {"Model", "LTI", "History"}
    # The model enters as is; the policy signals can only add small premiums.
    assert contributions["Model"].weight == pytest.approx(1.0)
    assert contributions["Model"].points == pytest.approx(0.5)
    assert contributions["LTI"].weight == pytest.approx(config.LTI_WEIGHT)
    assert contributions["History"].weight == pytest.approx(config.HISTORY_WEIGHT)


def test_premiums_alone_can_never_decline_an_applicant():
    """With a 0% model probability the two premiums must stay below the Decline band."""
    worst = blend_signals(0.0, 10.0, "Y")
    assert sum(c.points for c in worst) < config.MEDIUM_RISK_MAX
    assert classify_risk(sum(c.points for c in worst)) != "High"


def test_decision_boundaries():
    assert classify_risk(0.1499) == "Low"
    assert classify_risk(0.15) == "Medium"
    assert classify_risk(0.35) == "Medium"
    assert classify_risk(0.3501) == "High"


def test_lti_risk_bounds():
    assert lti_risk(0) == pytest.approx(0.0, abs=1e-9)
    assert 0 <= lti_risk(1000) <= 1  # the premium level never exceeds 1


def test_lti_premium_ramp():
    """Zero up to 30% LTI, full from 60%, linear in between."""
    assert lti_risk(0.10) == 0.0
    assert lti_risk(config.LTI_PREMIUM_START) == 0.0
    assert lti_risk(0.45) == pytest.approx(0.5)
    assert lti_risk(config.LTI_PREMIUM_FULL) == 1.0
    assert lti_risk(5.0) == 1.0
    levels = [lti_risk(x / 100) for x in range(0, 101)]
    assert levels == sorted(levels)  # never decreases as the loan grows


def test_ordinary_loan_to_income_adds_nothing_to_the_score():
    """The model already prices LTI; below 30% the score is just its probability."""
    for lti in (0.0, 0.10, 0.1667, 0.25, 0.30):
        assessment = _assessment(0.10, lti, "N")
        assert assessment.score == pytest.approx(0.10)


def test_default_profile_is_approved_when_the_model_sees_low_risk():
    """Regression: income 60k, loan 10k (LTI 16.7%), model 2% used to be Manual review."""
    assessment = _assessment(0.02, 10_000 / 60_000, "N")
    assert assessment.score == pytest.approx(0.02)
    assert assessment.level == "Low"
    assert assessment.decision == "Approve"


def test_prior_default_adds_its_premium_and_needs_a_very_low_model_probability():
    low = _assessment(0.04, 0.10, "Y")
    assert low.score == pytest.approx(0.04 + config.HISTORY_WEIGHT)
    assert low.level == "Low"  # still approvable when the model sees almost no risk
    assert _assessment(0.06, 0.10, "Y").level == "Medium"


def test_score_is_capped_at_one_and_never_below_the_model_probability():
    capped = _assessment(0.98, 1.0, "Y")
    assert capped.score == pytest.approx(1.0)
    assert capped.level == "High"
    for probability in (0.02, 0.2, 0.6, 0.98):
        for lti in (0.05, 0.4, 2.0):
            for prior in ("N", "Y"):
                assert _assessment(probability, lti, prior).score >= probability


def test_policy_grade_boundaries():
    assert determine_loan_grade(0.15, "N")[0] == "A"
    assert determine_loan_grade(0.5001, "N")[0] == "E"
    assert determine_loan_grade(0.10, "Y")[0] == "E"  # prior default overrides


def _assessment(probability: float, lti: float, previous_default: str) -> RiskAssessment:
    return RiskAssessment(
        model_probability=probability, raw_model_probability=probability,
        model_confidence=abs(2 * probability - 1), loan_to_income=lti,
        loan_grade="B", loan_grade_reason="",
        contributions=blend_signals(probability, lti, previous_default),
    )


LEVEL_CASES = [
    # level, model p, LTI, prior default, first advice line expected for that level
    ("Low", 0.05, 0.05, "N", "Proceed with the standard credit decision"),
    ("Medium", 0.20, 0.20, "N", "Route the file to a credit analyst"),
    ("High", 0.70, 0.40, "Y", "Decline the request as submitted"),
]


@pytest.mark.parametrize("level,probability,lti,previous_default,first_line", LEVEL_CASES)
def test_advice_for_each_level(level, probability, lti, previous_default, first_line):
    assessment = _assessment(probability, lti, previous_default)
    # Guards the scenario itself: the inputs really land in the intended level.
    assert assessment.level == level

    advice = build_advice(assessment)
    assert advice[0].startswith(first_line)
    assert all(isinstance(line, str) and line for line in advice)


def test_advice_differs_between_levels():
    first_lines = {
        build_advice(_assessment(p, lti, prior))[0]
        for _, p, lti, prior, _ in LEVEL_CASES
    }
    assert len(first_lines) == len(LEVEL_CASES)


@pytest.mark.parametrize(
    "probability,lti,previous_default,expected",
    [
        (0.05, 0.60, "N", "large relative to income"),       # LTI dominates
        (0.02, 0.01, "Y", "recorded prior default"),         # history dominates
        (0.90, 0.05, "N", "resembles historical defaults"),  # model dominates
    ],
)
def test_advice_names_the_top_risk_driver(probability, lti, previous_default, expected):
    advice = build_advice(_assessment(probability, lti, previous_default))
    assert advice[-1].startswith("Top driver:")
    assert expected in advice[-1]


def test_advice_has_no_driver_line_when_nothing_contributes():
    advice = build_advice(_assessment(0.0, 0.0, "N"))
    assert not any(line.startswith("Top driver:") for line in advice)


# --- Presentation-layer integrity (requirement 6 additions) -----------------
def test_inputs_fingerprint_changes_with_inputs():
    """Stale detection: a changed input must change the fingerprint."""
    a = inputs_fingerprint(dict(BASE_INPUT))
    b = inputs_fingerprint({**BASE_INPUT, "loan_amnt": 20000})
    assert a != b
    assert inputs_fingerprint(dict(BASE_INPUT)) == a  # stable for identical inputs


def test_policy_grade_labelled_as_heuristic():
    """The sidebar must not present the policy grade as a lender-assigned grade."""
    app_source = (config.PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert '"**Loan grade**"' not in app_source, (
        "app.py still uses the misleading 'Loan grade' label"
    )
    assert "Policy grade</strong>" in app_source
    # and must clarify it is internal, not lender-assigned
    assert "not a" in app_source and "lender-assigned" in app_source


def test_readme_confusion_matrix_matches_metrics():
    """Regression: README metrics must equal the saved evaluation report."""
    readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    m = load_metrics()
    tn, fp, fn, tp = (
        m["confusion_matrix"]["tn"],
        m["confusion_matrix"]["fp"],
        m["confusion_matrix"]["fn"],
        m["confusion_matrix"]["tp"],
    )
    expected = f"{tn:,} / {fp:,} / {fn:,} / {tp:,}"
    assert expected in readme, f"README confusion matrix should contain '{expected}'"


def test_readme_states_probabilities_are_uncalibrated():
    readme = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "not calibrated" in readme