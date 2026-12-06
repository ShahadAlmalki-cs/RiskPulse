"""Back-test the RiskPulse decision policy against observed defaults.

For every applicant it computes the decision the application would show
(Approve / Manual review / Decline) and compares it with whether the loan
actually defaulted. The policy score is compared with a model-only split that
uses the same 15%/35% bands on the model probability alone.

The decisions come from the production code in ``src.risk``, so this script
cannot drift from what the dashboard does.

Usage
-----
    python backtest_policy.py                 # hold-out test split (same rows as models/metrics.json)
    python backtest_policy.py --cv            # 5-fold out-of-fold predictions over all applicants
    python backtest_policy.py --out reports/policy_backtest.md

The hold-out mode uses the persisted model on the test split it never saw.
The ``--cv`` mode trains five fresh models and scores each applicant with the
model that did not see them, which gives a larger and steadier sample.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src import config
from src.artifacts import load_pipeline
from src.data_prep import clean_data, load_raw_data, split_features_target
from src.risk import (
    DECISION_BY_LEVEL,
    RiskAssessment,
    blend_signals,
    classify_risk,
    correct_model_probability,
)

DECISIONS = ("Approve", "Manual review", "Decline")


# --- Decisions --------------------------------------------------------------
def policy_decisions(
    probabilities: np.ndarray, applicants: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Return (score, decision) for each applicant using the production policy."""
    loan_to_income = applicants["loan_amnt"] / applicants["person_income"]
    scores: list[float] = []
    decisions: list[str] = []
    for probability, ratio, flag in zip(
        probabilities, loan_to_income, applicants["cb_person_default_on_file"]
    ):
        clipped = correct_model_probability(float(probability))
        assessment = RiskAssessment(
            model_probability=clipped,
            raw_model_probability=float(probability),
            model_confidence=0.0,
            loan_to_income=float(ratio),
            loan_grade="",
            loan_grade_reason="",
            contributions=blend_signals(clipped, float(ratio), str(flag)),
        )
        scores.append(assessment.score)
        decisions.append(assessment.decision)
    return np.array(scores), np.array(decisions)


def model_only_decisions(probabilities: np.ndarray) -> np.ndarray:
    """Same bands, applied to the model probability alone."""
    return np.array(
        [
            DECISION_BY_LEVEL[classify_risk(correct_model_probability(float(p)))]
            for p in probabilities
        ]
    )


# --- Metrics ----------------------------------------------------------------
def band_table(decisions: np.ndarray, defaulted: np.ndarray) -> pd.DataFrame:
    """Size, default rate and defaults inside each decision band."""
    total = len(decisions)
    total_defaults = int(defaulted.sum())
    rows = []
    for decision in DECISIONS:
        mask = decisions == decision
        count = int(mask.sum())
        defaults = int(defaulted[mask].sum())
        rows.append(
            {
                "decision": decision,
                "applicants": count,
                "share": count / total,
                "default_rate": defaults / count if count else float("nan"),
                "defaults_inside": defaults,
                "share_of_defaults": defaults / total_defaults if total_defaults else 0.0,
            }
        )
    return pd.DataFrame(rows).set_index("decision")


def summary(
    decisions: np.ndarray, defaulted: np.ndarray, ranking_score: np.ndarray
) -> dict[str, float]:
    """Headline numbers for one way of splitting applicants."""
    defaults = defaulted == 1
    return {
        "roc_auc": float(roc_auc_score(defaulted, ranking_score)),
        "approve_share": float((decisions == "Approve").mean()),
        "missed_defaults": float((defaults & (decisions == "Approve")).sum() / defaults.sum()),
        "caught_defaults": float((defaults & (decisions == "Decline")).sum() / defaults.sum()),
        "good_declined": float(
            (~defaults & (decisions == "Decline")).sum() / (~defaults).sum()
        ),
    }


# --- Data -------------------------------------------------------------------
def holdout_probabilities() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The persisted model scored on the test split it never saw."""
    features, target = split_features_target(clean_data(load_raw_data()))
    _, test_x, _, test_y = train_test_split(
        features,
        target,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=target,
    )
    probabilities = load_pipeline().predict_proba(test_x)[:, 1]
    return test_x, test_y.to_numpy(), probabilities


def out_of_fold_probabilities(folds: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Each applicant scored by a model trained without them."""
    from train_model import build_pipeline  # local import: only --cv needs it

    features, target = split_features_target(clean_data(load_raw_data()))
    probabilities = cross_val_predict(
        build_pipeline(),
        features,
        target,
        cv=StratifiedKFold(folds, shuffle=True, random_state=config.RANDOM_STATE),
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    return features, target.to_numpy(), probabilities


# --- Report -----------------------------------------------------------------
def _pct(value: float, digits: int = 1) -> str:
    return "n/a" if value != value else f"{value:.{digits}%}"


def render_markdown(
    label: str,
    defaulted: np.ndarray,
    policy: pd.DataFrame,
    model_only: pd.DataFrame,
    policy_summary: dict[str, float],
    model_summary: dict[str, float],
) -> str:
    """README-ready tables."""
    lines = [
        f"**Policy backtest** ({label}; {len(defaulted):,} applicants, "
        f"overall default rate {_pct(defaulted.mean())}):",
        "",
        "| Decision | Policy score: share | Policy score: default rate | "
        "Policy score: defaults inside | Model only: share | "
        "Model only: default rate | Model only: defaults inside |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for decision in DECISIONS:
        p, m = policy.loc[decision], model_only.loc[decision]
        lines.append(
            f"| {decision} | {_pct(p.share)} | {_pct(p.default_rate)} | "
            f"{_pct(p.share_of_defaults, 0)} | {_pct(m.share)} | "
            f"{_pct(m.default_rate)} | {_pct(m.share_of_defaults, 0)} |"
        )
    lines += [
        "",
        "| Measure | Policy score | Model only |",
        "| --- | --- | --- |",
        f"| ROC AUC of the ranking | {policy_summary['roc_auc']:.3f} | "
        f"{model_summary['roc_auc']:.3f} |",
        f"| Applicants approved | {_pct(policy_summary['approve_share'])} | "
        f"{_pct(model_summary['approve_share'])} |",
        f"| Defaults approved (missed, share of all defaults) | "
        f"{_pct(policy_summary['missed_defaults'])} | {_pct(model_summary['missed_defaults'])} |",
        f"| Defaults declined (caught, share of all defaults) | "
        f"{_pct(policy_summary['caught_defaults'])} | {_pct(model_summary['caught_defaults'])} |",
        f"| Good applicants declined (share of non-defaults) | "
        f"{_pct(policy_summary['good_declined'])} | {_pct(model_summary['good_declined'])} |",
        "",
        "Bands: Approve below "
        f"{config.LOW_RISK_MAX:.0%}, Manual review up to {config.MEDIUM_RISK_MAX:.0%}, "
        "Decline above. \"Defaults inside\" is the share of all observed defaults that "
        "fall in that band.",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv", action="store_true", help="use 5-fold out-of-fold predictions")
    parser.add_argument("--folds", type=int, default=5, help="folds for --cv (default 5)")
    parser.add_argument("--out", type=Path, help="also write the markdown to this file")
    args = parser.parse_args()

    if args.cv:
        applicants, defaulted, probabilities = out_of_fold_probabilities(args.folds)
        label = f"{args.folds}-fold out-of-fold predictions"
    else:
        applicants, defaulted, probabilities = holdout_probabilities()
        label = "hold-out test split"

    scores, policy_labels = policy_decisions(probabilities, applicants)
    model_labels = model_only_decisions(probabilities)

    markdown = render_markdown(
        label,
        defaulted,
        band_table(policy_labels, defaulted),
        band_table(model_labels, defaulted),
        summary(policy_labels, defaulted, scores),
        summary(model_labels, defaulted, probabilities),
    )
    print(markdown)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown + "\n", encoding="utf-8")
        print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
