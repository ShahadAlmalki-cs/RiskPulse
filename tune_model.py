"""Tune the RandomForest regularisation with cross-validation, on training data only.

A fully grown forest (``max_depth=None, min_samples_leaf=1``) memorises the
training set: its training ROC AUC is 1.0 and the pickled pipeline is 55 MB. This
script cross-validates a small grid of ``max_depth`` and ``min_samples_leaf`` on
the TRAINING split (the hold-out test split is never touched), records the
cross-validated PR-AUC, ROC AUC and Brier score and the size of each fitted
pipeline, and picks the smallest model that does not lose notable PR-AUC.

Selection rule: among all configurations whose mean cross-validated PR-AUC is
within one standard error of the best one, take the one with the smallest pickle.

Products:
    models/tuning_results.json     every configuration and the chosen one

The chosen values are then set in ``src/config.py`` (RF_MAX_DEPTH and
RF_MIN_SAMPLES_LEAF) and used by ``train_model.py``.

Run from the project root:  python tune_model.py
It writes after every configuration, so an interrupted run can simply be
restarted: finished configurations are skipped. ``--limit N`` runs at most N new
configurations per invocation.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import warnings

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config
from src.data_prep import clean_data, load_raw_data, split_features_target
from train_model import build_pipeline

GRID_MAX_DEPTH = (None, 12, 18)
GRID_MIN_SAMPLES_LEAF = (1, 2, 3, 5, 10, 20)
FOLDS = 5
RESULTS_PATH = config.MODELS_DIR / "tuning_results.json"


def choose_configuration(results: list[dict], folds: int = FOLDS) -> dict:
    """Smallest pickle among the configurations within one standard error of the best."""
    best = max(results, key=lambda r: r["cv_pr_auc"])
    standard_error = best["cv_pr_auc_std"] / math.sqrt(folds)
    floor = best["cv_pr_auc"] - standard_error
    candidates = [r for r in results if r["cv_pr_auc"] >= floor]
    return min(candidates, key=lambda r: (r["size_mb"], -r["cv_pr_auc"]))


def evaluate_configuration(max_depth, min_samples_leaf, X_train, y_train) -> dict:
    """Cross-validate one configuration and measure the fitted pipeline."""
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pr_auc, roc_auc, brier = [], [], []
    for fit_rows, val_rows in folds.split(X_train, y_train):
        pipeline = build_pipeline(max_depth, min_samples_leaf)
        pipeline.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
        proba = pipeline.predict_proba(X_train.iloc[val_rows])[:, 1]
        truth = y_train.iloc[val_rows]
        pr_auc.append(average_precision_score(truth, proba))
        roc_auc.append(roc_auc_score(truth, proba))
        brier.append(brier_score_loss(truth, proba))

    full = build_pipeline(max_depth, min_samples_leaf).fit(X_train, y_train)
    buffer = io.BytesIO()
    joblib.dump(full, buffer)
    return {
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "cv_pr_auc": round(float(np.mean(pr_auc)), 4),
        "cv_pr_auc_std": round(float(np.std(pr_auc)), 4),
        "cv_roc_auc": round(float(np.mean(roc_auc)), 4),
        "cv_brier": round(float(np.mean(brier)), 4),
        "train_roc_auc": round(float(roc_auc_score(y_train, full.predict_proba(X_train)[:, 1])), 4),
        "size_mb": round(len(buffer.getvalue()) / 1e6, 1),
    }


def _key(max_depth, min_samples_leaf) -> str:
    return f"{max_depth}|{min_samples_leaf}"


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Cross-validated RandomForest tuning")
    parser.add_argument("--limit", type=int, default=None, help="run at most N new configurations")
    args = parser.parse_args()

    X, y = split_features_target(clean_data(load_raw_data()))
    X_train, _, y_train, _ = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    done: dict[str, dict] = {}
    if RESULTS_PATH.exists():
        for row in json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["results"]:
            done[_key(row["max_depth"], row["min_samples_leaf"])] = row

    ran = 0
    for max_depth in GRID_MAX_DEPTH:
        for min_samples_leaf in GRID_MIN_SAMPLES_LEAF:
            key = _key(max_depth, min_samples_leaf)
            if key in done:
                continue
            if args.limit is not None and ran >= args.limit:
                break
            row = evaluate_configuration(max_depth, min_samples_leaf, X_train, y_train)
            done[key] = row
            ran += 1
            print(
                f"max_depth={max_depth!s:>4}  min_samples_leaf={min_samples_leaf:>2}  "
                f"CV PR-AUC {row['cv_pr_auc']:.4f} (+/-{row['cv_pr_auc_std']:.4f})  "
                f"CV ROC AUC {row['cv_roc_auc']:.4f}  Brier {row['cv_brier']:.4f}  "
                f"train AUC {row['train_roc_auc']:.3f}  {row['size_mb']:>5.1f} MB",
                flush=True,
            )
            _save(done)

    _save(done)
    total = len(GRID_MAX_DEPTH) * len(GRID_MIN_SAMPLES_LEAF)
    if len(done) < total:
        print(f"\n{len(done)}/{total} configurations done; run again to finish.")
        return
    chosen = choose_configuration(list(done.values()))
    print(
        f"\nChosen: max_depth={chosen['max_depth']}, min_samples_leaf={chosen['min_samples_leaf']} "
        f"({chosen['size_mb']} MB, CV PR-AUC {chosen['cv_pr_auc']:.4f}). "
        "Set RF_MAX_DEPTH and RF_MIN_SAMPLES_LEAF in src/config.py to these values, "
        "then run train_model.py."
    )


def _save(done: dict[str, dict]) -> None:
    rows = sorted(
        done.values(),
        key=lambda r: (r["max_depth"] is not None, r["max_depth"] or 0, r["min_samples_leaf"]),
    )
    payload = {
        "folds": FOLDS,
        "tuned_on": "training split only; the test split is not used",
        "selection_rule": (
            "smallest pickle among configurations whose mean CV PR-AUC is within one "
            "standard error of the best"
        ),
        "results": rows,
    }
    if len(rows) == len(GRID_MAX_DEPTH) * len(GRID_MIN_SAMPLES_LEAF):
        chosen = choose_configuration(rows)
        payload["chosen"] = {
            "max_depth": chosen["max_depth"],
            "min_samples_leaf": chosen["min_samples_leaf"],
        }
    config.MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
