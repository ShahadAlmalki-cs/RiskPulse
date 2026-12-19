"""Loaders for the trained artifacts kept in ``models/``.

``load_*`` functions are plain Python (no Streamlit) so they can be reused by
scripts and tests; the app wraps them in ``st.cache_resource``/``st.cache_data``.
"""

from __future__ import annotations

import json
import warnings
from importlib import metadata
from typing import Any, Mapping

import joblib
import pandas as pd

from src import config
from src.features import assert_schema_compatible, build_model_frame, load_schema

# Libraries whose versions decide whether the pickled pipeline can be trusted.
CRITICAL_PACKAGES = ("scikit-learn", "pandas", "numpy", "joblib")
# scikit-learn must match exactly: its estimators have no cross-version pickle
# guarantee, and a mismatch can fail late or silently change predictions.
EXACT_MATCH_PACKAGES = ("scikit-learn",)
# numpy pickles are not readable across major versions (1.x vs 2.x).
MAJOR_MATCH_PACKAGES = ("numpy",)
# Any other difference (pandas, joblib) is reported as a warning only.


class ArtifactVersionError(RuntimeError):
    """The installed libraries cannot safely load the saved model."""


def installed_versions() -> dict[str, str]:
    """Versions of the critical packages in the running environment."""
    versions: dict[str, str] = {}
    for name in CRITICAL_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def recorded_versions(schema: Mapping[str, Any]) -> dict[str, str]:
    """Versions stored with the model (older schemas only recorded scikit-learn)."""
    recorded = dict(schema.get("library_versions") or {})
    if "scikit-learn" not in recorded and schema.get("sklearn_version"):
        recorded["scikit-learn"] = str(schema["sklearn_version"])
    return recorded


def _major(version: str) -> str:
    return version.split(".")[0]


def verify_library_versions(
    recorded: Mapping[str, str], installed: Mapping[str, str]
) -> list[str]:
    """Compare the training-time versions with the installed ones.

    Raises ``ArtifactVersionError`` for a blocking mismatch (scikit-learn not
    identical, numpy of another major version, or a required package missing)
    and returns warning messages for harmless differences (pandas, joblib).
    """
    blocking: list[str] = []
    notes: list[str] = []
    for name, trained_with in recorded.items():
        current = installed.get(name, "not installed")
        if current == trained_with:
            continue
        message = f"{name}: model saved with {trained_with}, installed {current}"
        if current == "not installed":
            (blocking if name in EXACT_MATCH_PACKAGES + MAJOR_MATCH_PACKAGES else notes).append(message)
        elif name in EXACT_MATCH_PACKAGES:
            blocking.append(message)
        elif name in MAJOR_MATCH_PACKAGES and _major(current) != _major(trained_with):
            blocking.append(message)
        else:
            notes.append(message)
    if blocking:
        raise ArtifactVersionError(
            "The saved model cannot be loaded safely with these library versions: "
            + "; ".join(blocking)
            + ". Install the pinned versions with `pip install -r requirements.txt`, "
            "or retrain the model with `python train_model.py`."
        )
    return notes


def load_pipeline(
    path=config.PIPELINE_PATH,
    *,
    check_versions: bool = True,
    schema_path=config.SCHEMA_PATH,
):
    """Load the fitted preprocessing + classifier pipeline.

    Before unpickling anything, the installed scikit-learn / numpy / pandas /
    joblib versions are compared with the ones recorded in ``feature_schema.json``
    when the model was trained (see ``verify_library_versions``). ``schema_path``
    names the schema that belongs to ``path``; pass it when loading a pipeline that
    is not the default one.
    """
    if check_versions:
        for note in verify_library_versions(
            recorded_versions(load_schema(schema_path)), installed_versions()
        ):
            warnings.warn(note, RuntimeWarning, stacklevel=2)
    return joblib.load(path)


def load_metrics(path=config.METRICS_PATH) -> dict[str, Any]:
    """Load the evaluation report produced by ``train_model.py``."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return data


def load_reference_profiles(path=config.REFERENCE_DATASET_PATH) -> pd.DataFrame:
    """Load the historical loan-to-income values behind the portfolio view.

    Returns an empty frame when the reference data is unavailable so the app
    can still score individual applicants.
    """
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    return frame.drop(columns=config.TARGET_COLUMN, errors="ignore")


def default_class_index(pipeline) -> int:
    """Column of ``predict_proba`` that corresponds to the default class."""
    classifier = pipeline.named_steps["model"]
    return list(classifier.classes_).index(1)


def predict_default_probability(pipeline, values: Mapping[str, object]) -> float:
    """Score one applicant and return the probability of default.

    Raises ``ValueError`` on unknown categories (the pipeline's encoder is
    configured with ``handle_unknown="error"``) so callers can surface a clear
    application error instead of a silent zero.
    """
    schema = load_schema()
    frame = build_model_frame(values, schema=schema)
    assert_schema_compatible(frame, schema)
    proba = pipeline.predict_proba(frame)
    return float(proba[0][default_class_index(pipeline)])
