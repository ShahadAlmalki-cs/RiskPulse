"""Compare candidate models, with and without monotonic constraints (training data only)."""

from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src import config
from src.data_prep import clean_data, load_raw_data, split_features_target
from train_model import build_pipeline

# +1: a higher value never lowers the risk. -1: a higher value never raises it.
DIRECTIONS = {"loan_amnt": 1, "loan_percent_income": 1, "person_income": -1}


def main() -> None:
    X, y = split_features_target(clean_data(load_raw_data()))
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )

    # One entry per encoded column: numeric columns come first, then one-hot columns.
    encoded = build_pipeline()[:-1].fit(X_train).get_feature_names_out()
    constraints = [DIRECTIONS.get(name.split("__", 1)[1], 0) for name in encoded]

    boosting = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, random_state=config.RANDOM_STATE
    )
    forest = RandomForestClassifier(
        n_estimators=config.RF_N_ESTIMATORS,
        max_depth=config.RF_MAX_DEPTH,
        min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    candidates = {
        "Random Forest": build_pipeline().set_params(model=clone(forest)),
        "Random Forest + constraints": build_pipeline().set_params(
            model=clone(forest), model__monotonic_cst=constraints
        ),
        "Gradient Boosting": build_pipeline().set_params(
            model=clone(boosting), model__monotonic_cst=None
        ),
        "Gradient Boosting + constraints": build_pipeline().set_params(
            model=clone(boosting), model__monotonic_cst=constraints
        ),
    }

    folds = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    print(f"{'model':34}{'PR-AUC':>8}{'ROC AUC':>9}{'Brier':>8}")
    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline, X_train, y_train, cv=folds,
            scoring=["average_precision", "roc_auc", "neg_brier_score"],
        )
        print(
            f"{name:34}{scores['test_average_precision'].mean():8.3f}"
            f"{scores['test_roc_auc'].mean():9.3f}"
            f"{-scores['test_neg_brier_score'].mean():8.3f}"
        )
        
        
        

if __name__ == "__main__":
    main()