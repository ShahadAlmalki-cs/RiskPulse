"""Train and persist the RiskPulse Set C credit-risk pipeline.

Products (all under ``models/``):
    risk_pipeline.pkl     Pipeline(imputer + encoder + RandomForest)
    feature_schema.json   feature names, order, categories, missing policy
    metrics.json          hold-out evaluation report, incl. a threshold sweep and
                          the precision-recall curve
    precision_recall_curve.png
                          the curve with the swept thresholds marked (needs matplotlib)

Run from the project root:  python train_model.py
"""

import json
import platform

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.artifacts import installed_versions
from src.data_prep import clean_data, load_raw_data, split_features_target

# The headline precision / recall / F1 / accuracy in metrics.json use this cut-off,
# a convention. The dashboard does not apply it: it decides on policy score bands.
DEFAULT_THRESHOLD = 0.5
# Cut-offs reported side by side. 0.15 and 0.35 are the policy's own band edges
# (config.LOW_RISK_MAX and config.MEDIUM_RISK_MAX), the rest span the usual range.
THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
PR_CURVE_PATH = config.MODELS_DIR / "precision_recall_curve.png"
MAX_CURVE_POINTS = 200


def build_pipeline(
    learning_rate: float = config.GB_LEARNING_RATE,
    max_leaf_nodes: int = config.GB_MAX_LEAF_NODES,
) -> Pipeline:
    """Pre-pricing pipeline: impute and encode, then classify.

    Gradient boosting with monotonic constraints, so that a larger loan never
    lowers the predicted risk and a higher income never raises it.
    """
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median"))]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "encode",
                OneHotEncoder(
                    categories=[
                        list(config.HOME_OWNERSHIP_OPTIONS),
                        list(config.LOAN_INTENT_OPTIONS),
                        list(config.DEFAULT_ON_FILE_OPTIONS),
                    ],
                    handle_unknown="error",
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, list(config.MODEL_NUMERIC_FEATURES)),
            ("cat", categorical, list(config.MODEL_CATEGORICAL_FEATURES)),
        ]
    )
    # One entry per encoded column: numeric columns come first, then the
    # one-hot columns, which are left unconstrained (0).
    one_hot_columns = (
        len(config.HOME_OWNERSHIP_OPTIONS)
        + len(config.LOAN_INTENT_OPTIONS)
        + len(config.DEFAULT_ON_FILE_OPTIONS)
    )
    constraints = [
        config.MONOTONIC_CONSTRAINTS.get(name, 0)
        for name in config.MODEL_NUMERIC_FEATURES
    ] + [0] * one_hot_columns

    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_iter=config.GB_MAX_ITER,
        monotonic_cst=constraints,
        random_state=config.RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def threshold_report(
    y_true: pd.Series, proba: np.ndarray, thresholds: tuple[float, ...] = THRESHOLDS
) -> list[dict]:
    """Precision, recall, F1 and accuracy for the default class at each cut-off.

    An applicant is flagged as a likely default when ``probability >= threshold``.
    Raising the threshold flags fewer applicants: precision tends to rise while
    recall (the share of defaults caught) can only fall.
    """
    y = np.asarray(y_true)
    rows = []
    for threshold in thresholds:
        pred = (proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                "accuracy": round(float(accuracy_score(y, pred)), 4),
                "flagged_share": round(float(pred.mean()), 4),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return rows


def precision_recall_points(y_true: pd.Series, proba: np.ndarray) -> dict:
    """The precision-recall curve as plain lists (at most ``MAX_CURVE_POINTS``)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # The last (precision=1, recall=0) point has no threshold; keep arrays aligned.
    precision, recall = precision[:-1], recall[:-1]
    if len(thresholds) > MAX_CURVE_POINTS:
        keep = np.linspace(0, len(thresholds) - 1, MAX_CURVE_POINTS).astype(int)
        precision, recall, thresholds = precision[keep], recall[keep], thresholds[keep]
    return {
        "threshold": [round(float(t), 4) for t in thresholds],
        "precision": [round(float(v), 4) for v in precision],
        "recall": [round(float(v), 4) for v in recall],
    }


def plot_precision_recall(
    curve: dict, report: list[dict], base_rate: float, path=PR_CURVE_PATH
) -> bool:
    """Save the curve with the swept thresholds marked. Returns False without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.plot(curve["recall"], curve["precision"], color="#3569D4", linewidth=2, label="Gradient Boosting")
    ax.axhline(base_rate, color="#7A8599", linestyle="--", linewidth=1, label=f"Chance ({base_rate:.1%} default rate)")
    ax.scatter([r["recall"] for r in report], [r["precision"] for r in report], color="#0B1528", zorder=3, s=22)
    for row in report:
        ax.annotate(
            f"{row['threshold']:.2f}",
            (row["recall"], row["precision"]),
            textcoords="offset points",
            xytext=(5, 6),
            fontsize=7.5,
            color="#0B1528",
        )
    ax.set_xlabel("Recall (share of defaults caught)")
    ax.set_ylabel("Precision (share of flags that default)")
    ax.set_title("Precision-recall curve, hold-out test set")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= DEFAULT_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, pred)
    tn, fp, fn, tp = cm.ravel()
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    return {
        "feature_set": "C (pre-pricing, pre-approval)",
        "decision_threshold": DEFAULT_THRESHOLD,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "brier": round(float(brier_score_loss(y_test, proba)), 4),
        "default_recall": round(float(tp / (tp + fn)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "threshold_report": threshold_report(y_test, proba),
        "precision_recall_curve": precision_recall_points(y_test, proba),
        "n_train": None,  # filled by caller
        "n_test": int(len(X_test)),
        "test_default_rate": round(float(y_test.mean()), 4),
        "per_class": {
            str(label): {
                "precision": round(float(report[str(label)]["precision"]), 4),
                "recall": round(float(report[str(label)]["recall"]), 4),
                "f1_score": round(float(report[str(label)]["f1-score"]), 4),
                "support": int(report[str(label)]["support"]),
            }
            for label in sorted(y_test.unique())
        },
    }


def print_threshold_report(report: list[dict]) -> None:
    print(f"\nDefault class at different cut-offs (headline metrics use {DEFAULT_THRESHOLD}):")
    print("  threshold  precision  recall     f1  flagged")
    for row in report:
        print(
            f"  {row['threshold']:>9.2f}  {row['precision']:>9.4f}  {row['recall']:>6.4f}"
            f"  {row['f1']:.4f}  {row['flagged_share']:>7.1%}"
        )


def main() -> None:
    raw = clean_data(load_raw_data())
    X, y = split_features_target(raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    metrics["n_train"] = int(len(X_train))
    metrics["train_default_rate"] = round(float(y_train.mean()), 4)
    metrics["feature_names"] = list(X.columns)
    metrics["encoded_feature_names"] = [
        name.replace("num__", "").replace("cat__", "")
        for name in pipeline.named_steps["preprocess"].get_feature_names_out()
    ]
    metrics["excluded_features"] = {
        "loan_grade": "post-decision pricing label; not available at application",
        "loan_int_rate": "set by the lender at pricing; not available pre-approval",
    }
    metrics["missing_value_policy"] = {
        "numeric": "median imputation (fitted on train only)",
        "categorical": "most_frequent imputation (fitted on train only)",
    }
    metrics["sklearn_version"] = sklearn.__version__
    metrics["python_version"] = platform.python_version()
    metrics["random_state"] = config.RANDOM_STATE

    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"Precision       : {metrics['precision']:.4f}")
    print(f"Recall          : {metrics['recall']:.4f}")
    print(f"F1              : {metrics['f1']:.4f}")
    print(f"ROC AUC         : {metrics['roc_auc']:.4f}")
    print(f"PR AUC          : {metrics['pr_auc']:.4f}")
    print(f"Brier           : {metrics['brier']:.4f}")
    print(f"Default recall  : {metrics['default_recall']:.4f}")
    print(f"Confusion matrix: {metrics['confusion_matrix']}")
    print_threshold_report(metrics["threshold_report"])

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, config.PIPELINE_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    schema = {
        "feature_set": "C (pre-pricing, pre-approval)",
        "raw_input_columns": list(X.columns),
        "numeric": list(config.MODEL_NUMERIC_FEATURES),
        # Range of every numeric feature in the training split. The app warns when
        # an application falls outside it, because the forest only extrapolates there.
        "numeric_ranges": {
            column: {"min": float(X_train[column].min()), "max": float(X_train[column].max())}
            for column in config.MODEL_NUMERIC_FEATURES
        },
        "categorical": {
            "person_home_ownership": list(config.HOME_OWNERSHIP_OPTIONS),
            "loan_intent": list(config.LOAN_INTENT_OPTIONS),
            "cb_person_default_on_file": list(config.DEFAULT_ON_FILE_OPTIONS),
        },
        "encoded_feature_names": metrics["encoded_feature_names"],
        "n_encoded_features": len(metrics["encoded_feature_names"]),
        "target": config.TARGET_COLUMN,
        "excluded": metrics["excluded_features"],
        "missing_value_policy": metrics["missing_value_policy"],
        "sklearn_version": sklearn.__version__,
        # Checked by src.artifacts.load_pipeline before the pickle is opened.
        "library_versions": installed_versions(),
    }
    config.SCHEMA_PATH.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"\nPipeline saved to : {config.PIPELINE_PATH}")
    print(f"Schema saved to   : {config.SCHEMA_PATH}")
    print(f"Metrics saved to  : {config.METRICS_PATH}")
    if plot_precision_recall(
        metrics["precision_recall_curve"],
        metrics["threshold_report"],
        metrics["test_default_rate"],
    ):
        print(f"PR curve saved to : {PR_CURVE_PATH}")
    else:
        print("PR curve not drawn: install matplotlib (pip install -r requirements-dev.txt).")


if __name__ == "__main__":
    main()