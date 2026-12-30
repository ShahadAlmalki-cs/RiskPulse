"""Tune the gradient boosting model with cross-validation, on training data only.

This script cross-validates a small grid of ``learning_rate`` and
``max_leaf_nodes`` (monotonic constraints applied) on the TRAINING split; the
hold-out test split is never touched. It records PR-AUC, ROC AUC, Brier score and
the size of each fitted pipeline.

Selection rule: among all configurations whose mean cross-validated PR-AUC is
within one standard error of the best one, take the one with the smallest pickle.

Products:
    models/tuning_results.json     every configuration and the chosen one

The chosen values are then set in ``src/config.py`` (GB_LEARNING_RATE and
GB_MAX_LEAF_NODES) and used by ``train_model.py``.

Run from the project root:  python tune_model.py
It writes after every configuration, so an interrupted run can simply be
restarted: finished configurations are skipped. ``--limit N`` runs at most N new
configurations per invocation. Delete the results file after changing the model.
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

GRID_LEARNING_RATE = (0.03, 0.05, 0.1)
GRID_MAX_LEAF_NODES = (15, 31, 63)
FOLDS = 5
RESULTS_PATH = config.MODELS_DIR / "tuning_results.json"


def choose_configuration(results: list[dict], folds: int = FOLDS) -> dict:
    """Smallest pickle among the configurations within one standard error of the best."""
    best = max(results, key=lambda r: r["cv_pr_auc"])
    standard_error = best["cv_pr_auc_std"] / math.sqrt(folds)
    floor = best["cv_pr_auc"] - standard_error
    candidates = [r for r in results if r["cv_pr_auc"] >= floor]
    return min(candidates, key=lambda r: (r["size_mb"], -r["cv_pr_auc"]))


def evaluate_configuration(learning_rate, max_leaf_nodes, X_train, y_train) -> dict:
    """Cross-validate one configuration and measure the fitted pipeline."""
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    pr_auc, roc_auc, brier = [], [], []
    for fit_rows, val_rows in folds.split(X_train, y_train):
        pipeline = build_pipeline(learning_rate, max_leaf_nodes)
        pipeline.fit(X_train.iloc[fit_rows], y_train.iloc[fit_rows])
        proba = pipeline.predict_proba(X_train.iloc[val_rows])[:, 1]
        truth = y_train.iloc[val_rows]
        pr_auc.append(average_precision_score(truth, proba))
        roc_auc.append(roc_auc_score(truth, proba))
        brier.append(brier_score_loss(truth, proba))

    full = build_pipeline(learning_rate, max_leaf_nodes).fit(X_train, y_train)
    buffer = io.BytesIO()
    joblib.dump(full, buffer)
    return {
        "learning_rate": learning_rate,
        "max_leaf_nodes": max_leaf_nodes,
        "cv_pr_auc": round(float(np.mean(pr_auc)), 4),
        "cv_pr_auc_std": round(float(np.std(pr_auc)), 4),
        "cv_roc_auc": round(float(np.mean(roc_auc)), 4),
        "cv_brier": round(float(np.mean(brier)), 4),
        "train_roc_auc": round(float(roc_auc_score(y_train, full.predict_proba(X_train)[:, 1])), 4),
        "size_mb": round(len(buffer.getvalue()) / 1e6, 1),
    }


def _key(learning_rate, max_leaf_nodes) -> str:
    return f"{learning_rate}|{max_leaf_nodes}"


def main() -> None:
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="Cross-validated Gradient boosting tuning")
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
            done[_key(row["learning_rate"], row["max_leaf_nodes"])] = row

    ran = 0
    for learning_rate in GRID_LEARNING_RATE:
        for max_leaf_nodes in GRID_MAX_LEAF_NODES:
            key = _key(learning_rate, max_leaf_nodes)
            if key in done:
                continue
            if args.limit is not None and ran >= args.limit:
                break
            row = evaluate_configuration(learning_rate, max_leaf_nodes, X_train, y_train)
            done[key] = row
            ran += 1
            print(
                f"learning_rate={learning_rate:<5} max_leaf_nodes={max_leaf_nodes:>2}  "
                f"CV PR-AUC {row['cv_pr_auc']:.4f} (+/-{row['cv_pr_auc_std']:.4f})  "
                f"CV ROC AUC {row['cv_roc_auc']:.4f}  Brier {row['cv_brier']:.4f}  "
                f"train AUC {row['train_roc_auc']:.3f}  {row['size_mb']:>5.1f} MB",
                flush=True,
            )
            _save(done)

    _save(done)
    total = len(GRID_LEARNING_RATE) * len(GRID_MAX_LEAF_NODES)
    if len(done) < total:
        print(f"\n{len(done)}/{total} configurations done; run again to finish.")
        return
    chosen = choose_configuration(list(done.values()))
    print(
        f"\nChosen: learning_rate={chosen['learning_rate']}, max_leaf_nodes={chosen['max_leaf_nodes']} "
        f"({chosen['size_mb']} MB, CV PR-AUC {chosen['cv_pr_auc']:.4f}). "
        "Set GB_LEARNING_RATE and GB_MAX_LEAF_NODES in src/config.py to these values, "
        "then run train_model.py."
    )


def _save(done: dict[str, dict]) -> None:
    rows = sorted(
        done.values(),
        key=lambda r: (r["learning_rate"], r["max_leaf_nodes"]),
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
    if len(rows) == len(GRID_LEARNING_RATE) * len(GRID_MAX_LEAF_NODES):
        chosen = choose_configuration(rows)
        payload["chosen"] = {
            "learning_rate": chosen["learning_rate"],
            "max_leaf_nodes": chosen["max_leaf_nodes"],
        }
    config.MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()