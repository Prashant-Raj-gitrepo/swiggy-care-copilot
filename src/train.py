
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    cross_val_predict,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from xgboost import XGBClassifier

from src.features import prepare_features


SEED = 42

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

DATA_PATH = (
    ROOT / "data" / "processed" / "orders_model.csv"
)

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]

FP_COST = 15
FN_COST = 120


def build_preprocessor(numerical, categorical):

    return ColumnTransformer([
        (
            "numerical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                ("scaler", StandardScaler()),
            ]),
            numerical,
        ),
        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    )
                ),
            ]),
            categorical,
        ),
    ])


def build_pipeline(model, numerical, categorical):

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numerical, categorical
            )
        ),
        ("model", model),
    ])


def evaluate(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "average_precision": float(
            average_precision_score(
                y_true, probabilities
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "cost_inr": int(
            FP_COST * fp + FN_COST * fn
        ),
    }


def main():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(DATA_PATH)

    X, y, numerical, categorical = (
        prepare_features(orders)
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=SEED,
        )
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining class counts:")
    print(y_train.value_counts().to_string())

    print("\nTesting class counts:")
    print(y_test.value_counts().to_string())

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    results = []
    fitted_models = {}
    regularisation_results = []

    # ========================================
    # 1. LOGISTIC REGRESSION: L1 AND L2
    # ========================================

    for penalty in ["l1", "l2"]:

        name = f"Logistic Regression {penalty.upper()}"

        print(f"\nTraining {name}...")

        pipeline = build_pipeline(
            LogisticRegression(
                penalty=penalty,
                solver="liblinear",
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
            numerical,
            categorical,
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
        )

        pipeline.fit(X_train, y_train)

        coefficients = (
            pipeline.named_steps["model"].coef_
        )

        zero_count = int(
            np.isclose(coefficients, 0).sum()
        )

        regularisation_results.append({
            "penalty": penalty,
            "total_coefficients": int(
                coefficients.size
            ),
            "zero_coefficients": zero_count,
        })

        results.append({
            "model": name,
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
        })

        fitted_models[name] = pipeline

    # ========================================
    # 2. RANDOM FOREST GRID SEARCH
    # ========================================

    print("\nTuning Random Forest...")

    rf_pipeline = build_pipeline(
        RandomForestClassifier(
            class_weight="balanced",
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=2,
        ),
        numerical,
        categorical,
    )

    rf_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [2, 5],
    }

    rf_search = GridSearchCV(
        rf_pipeline,
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=1,
        refit=True,
        verbose=1,
    )

    rf_search.fit(X_train, y_train)

    rf_best = rf_search.best_estimator_

    fitted_models["Random Forest"] = rf_best

    results.append({
        "model": "Random Forest",
        "cv_roc_auc_mean": float(
            rf_search.best_score_
        ),
        "cv_roc_auc_std": float(
            rf_search.cv_results_["std_test_score"][
                rf_search.best_index_
            ]
        ),
    })

    print("RF best parameters:")
    print(rf_search.best_params_)

    # ========================================
    # 3. XGBOOST RANDOMISED SEARCH
    # ========================================

    print("\nTuning XGBoost...")

    imbalance_ratio = (
        (y_train == 0).sum()
        / (y_train == 1).sum()
    )

    xgb_pipeline = build_pipeline(
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=float(imbalance_ratio),
            random_state=SEED,
            n_jobs=2,
            verbosity=0,
        ),
        numerical,
        categorical,
    )

    xgb_parameters = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__subsample": [0.8, 1.0],
        "model__colsample_bytree": [0.8, 1.0],
        "model__reg_lambda": [1, 5, 10],
    }

    xgb_search = RandomizedSearchCV(
        xgb_pipeline,
        param_distributions=xgb_parameters,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=SEED,
        n_jobs=1,
        refit=True,
        verbose=1,
    )

    xgb_search.fit(X_train, y_train)

    fitted_models["XGBoost"] = (
        xgb_search.best_estimator_
    )

    results.append({
        "model": "XGBoost",
        "cv_roc_auc_mean": float(
            xgb_search.best_score_
        ),
        "cv_roc_auc_std": float(
            xgb_search.cv_results_["std_test_score"][
                xgb_search.best_index_
            ]
        ),
    })

    print("XGBoost best parameters:")
    print(xgb_search.best_params_)

    # ========================================
    # 4. SELECT CHAMPION
    # ========================================

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "cv_roc_auc_mean",
        ascending=False,
    )

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.round(4).to_string(index=False))

    champion_name = comparison.iloc[0]["model"]

    champion = fitted_models[champion_name]

    baseline = fitted_models[
        "Logistic Regression L2"
    ]

    print("\nSelected champion:", champion_name)

    # ========================================
    # 5. COST-BASED THRESHOLD SELECTION
    # ========================================

    print("\nOptimising business cost...")

    oof_probabilities = cross_val_predict(
        clone(champion),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    threshold_results = pd.DataFrame([
        evaluate(
            y_train,
            oof_probabilities,
            threshold,
        )
        for threshold in THRESHOLDS
    ])

    cost_table = threshold_results[
        [
            "threshold",
            "precision",
            "recall",
            "f1",
            "fp",
            "fn",
            "cost_inr",
        ]
    ]

    print("\n========== THRESHOLD COST TABLE ==========")
    print(cost_table.round(4).to_string(index=False))

    best_threshold = float(
        threshold_results.loc[
            threshold_results["cost_inr"].idxmin(),
            "threshold"
        ]
    )

    print("\nSelected threshold:", best_threshold)

    # ========================================
    # 6. TEST SET EVALUATION
    # ========================================

    test_probabilities = (
        champion.predict_proba(X_test)[:, 1]
    )

    final_metrics = evaluate(
        y_test,
        test_probabilities,
        best_threshold,
    )

    baseline_metrics = evaluate(
        y_test,
        baseline.predict_proba(X_test)[:, 1],
        0.5,
    )

    print("\n========== CHAMPION TEST RESULTS ==========")

    for key, value in final_metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    # ========================================
    # 7. REGULARISATION ANALYSIS
    # ========================================

    regularisation_df = pd.DataFrame(
        regularisation_results
    )

    print("\n========== L1 VS L2 ==========")
    print(regularisation_df.to_string(index=False))

    # ========================================
    # 8. RANDOM FOREST FEATURE IMPORTANCE
    # ========================================

    rf_model = rf_best.named_steps["model"]

    transformed_names = (
        rf_best.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    impurity_df = pd.DataFrame({
        "feature": transformed_names,
        "importance": rf_model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    )

    permutation = permutation_importance(
        rf_best,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )

    permutation_df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std,
    }).sort_values(
        "importance_mean",
        ascending=False,
    )

    print("\nRF OOB accuracy:", round(
        rf_model.oob_score_, 4
    ))

    print("\nTop 10 impurity features:")
    print(
        impurity_df.head(10)
        .round(4).to_string(index=False)
    )

    print("\nTop 10 permutation features:")
    print(
        permutation_df.head(10)
        .round(4).to_string(index=False)
    )

    # ========================================
    # 9. FAIRNESS ANALYSIS
    # ========================================

    fairness_data = pd.DataFrame({
        "city_tier": X_test["city_tier"].to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": (
            test_probabilities >= best_threshold
        ).astype(int),
    })

    fairness_results = []

    for tier in ["Metro", "Tier-2"]:

        group = fairness_data[
            fairness_data["city_tier"] == tier
        ]

        if group.empty:
            continue

        fairness_results.append({
            "city_tier": tier,
            "sample_size": len(group),
            "positive_cases": int(
                group["actual"].sum()
            ),
            "predicted_risk_share": float(
                group["predicted"].mean()
            ),
            "recall": recall_score(
                group["actual"],
                group["predicted"],
                zero_division=0,
            ),
            "precision": precision_score(
                group["actual"],
                group["predicted"],
                zero_division=0,
            ),
        })

    fairness_df = pd.DataFrame(fairness_results)

    print("\n========== FAIRNESS ANALYSIS ==========")
    print(fairness_df.round(4).to_string(index=False))

    gaps = {}

    if len(fairness_df) == 2:

        for metric in [
            "predicted_risk_share",
            "recall",
            "precision",
        ]:

            gaps[metric] = float(abs(
                fairness_df.iloc[0][metric]
                - fairness_df.iloc[1][metric]
            ))

        print("\nAbsolute fairness gaps:")
        print(json.dumps(gaps, indent=4))

    # ========================================
    # 10. SAVE MODELS AND METADATA
    # ========================================

    joblib.dump(
        baseline,
        MODELS_DIR / "model_v1.pkl",
    )

    joblib.dump(
        champion,
        MODELS_DIR / "model_v2.pkl",
    )

    metadata = {
        "champion": champion_name,
        "random_state": SEED,
        "risk_threshold": best_threshold,
        "feature_columns": X.columns.tolist(),
        "numerical_features": numerical,
        "categorical_features": categorical,
        "baseline_metrics": baseline_metrics,
        "champion_metrics": final_metrics,
        "fairness_gaps": gaps,
        "training_date": date.today().isoformat(),
    }

    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # ========================================
    # 11. MODEL REGISTRY
    # ========================================

    registry = [
        "# Refund Risk Model Registry",
        "",
        "## Model v1 — Baseline",
        "",
        "- Filename: model_v1.pkl",
        "- Training file: src/train.py",
        "- Model type: Logistic Regression L2",
        f"- Date: {date.today().isoformat()}",
        "- Threshold: 0.5",
        f"- Test ROC-AUC: "
        f"{baseline_metrics['roc_auc']:.4f}",
        f"- Test F1: {baseline_metrics['f1']:.4f}",
        "",
        "### Hyperparameters",
        "",
        "```text",
        str(
            baseline.named_steps["model"].get_params()
        ),
        "```",
        "",
        "## Model v2 — Champion",
        "",
        "- Filename: model_v2.pkl",
        "- Training file: src/train.py",
        f"- Model type: {champion_name}",
        f"- Date: {date.today().isoformat()}",
        f"- Threshold: {best_threshold}",
        f"- Test ROC-AUC: "
        f"{final_metrics['roc_auc']:.4f}",
        f"- Test F1: {final_metrics['f1']:.4f}",
        "",
        "### Hyperparameters",
        "",
        "```text",
        str(
            champion.named_steps["model"].get_params()
        ),
        "```",
    ]

    (MODELS_DIR / "model_registry.md").write_text(
        "\n".join(registry),
        encoding="utf-8",
    )

    # ========================================
    # 12. COMPREHENSIVE REPORT
    # ========================================

    report = [
        "# Refund Risk Modelling Report",
        "",
        f"Champion: {champion_name}",
        f"Random state: {SEED}",
        f"Training rows: {len(X_train)}",
        f"Testing rows: {len(X_test)}",
        f"Selected threshold: {best_threshold}",
        "",
    ]

    sections = {
        "Cross-validation comparison": comparison,
        "L1 and L2 regularisation": regularisation_df,
        "Threshold cost analysis": cost_table,
        "Final test metrics": pd.DataFrame(
            [final_metrics]
        ),
        "RF impurity importance": impurity_df,
        "RF permutation importance": permutation_df,
        "Fairness analysis": fairness_df,
    }

    for heading, table in sections.items():

        report.extend([
            f"## {heading}",
            "",
            "```text",
            table.round(4).to_string(index=False),
            "```",
            "",
        ])

    report.extend([
        "## Random Forest OOB accuracy",
        "",
        str(round(rf_model.oob_score_, 4)),
        "",
        "## Fairness gaps",
        "",
        "```text",
        json.dumps(gaps, indent=4),
        "```",
        "",
        "## Limitations",
        "",
        "- The dataset is synthetic.",
        "- Customer segments were constructed from "
        "the full dataset for exploratory analysis.",
        "- This introduces potential information "
        "leakage into predictive evaluation.",
        "- Hyperparameter selection and threshold "
        "selection reuse training folds.",
        "- Fairness estimates may be unstable for "
        "groups with few positive cases.",
        "- Model scores are not calibrated.",
        "- Actual delivery time must be available.",
        "- Predictions support human review, "
        "not automatic refund decisions.",
    ])

    (DOCS_DIR / "refund_model_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========== SAVED ARTIFACTS ==========")
    print("models/model_v1.pkl")
    print("models/model_v2.pkl")
    print("models/model_metadata.json")
    print("models/model_registry.md")
    print("docs/refund_model_report.md")

    print("\nFinal training completed successfully.")


if __name__ == "__main__":
    main()
