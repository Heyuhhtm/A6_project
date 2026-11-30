"""Synthetic data generation, multi-model ML pipelines, and evaluation logic for Project 3 (ML)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FEATURE_COLUMNS = [
    "attendance",
    "assignment_rate",
    "practice_average",
    "study_hours",
    "quiz_average",
]


def generate_synthetic_students(
    n: int = 600,
    seed: int = 42,
    noise_std: float = 6.0,
    risk_cutoff: float = 55.0,
) -> pd.DataFrame:
    """Generate deterministic synthetic teaching records (not real student data)."""
    rng = np.random.default_rng(seed)
    attendance = rng.uniform(45, 100, n)
    assignment_rate = rng.uniform(30, 100, n)
    practice_average = rng.uniform(25, 100, n)
    study_hours = np.clip(rng.normal(13, 5, n), 1, 30)
    quiz_average = np.clip(0.55 * practice_average + 0.30 * assignment_rate + rng.normal(10, 8, n), 20, 100)
    noise = rng.normal(0, noise_std, n)

    raw_score = (
        0.22 * attendance
        + 0.24 * assignment_rate
        + 0.28 * practice_average
        + 0.16 * quiz_average
        + 0.55 * study_hours
        + noise
    )
    final_score = np.clip(raw_score, 0, 100)
    at_risk = (final_score < risk_cutoff).astype(int)

    return pd.DataFrame(
        {
            "attendance": np.round(attendance, 1),
            "assignment_rate": np.round(assignment_rate, 1),
            "practice_average": np.round(practice_average, 1),
            "study_hours": np.round(study_hours, 1),
            "quiz_average": np.round(quiz_average, 1),
            "final_score": np.round(final_score, 2),
            "at_risk": at_risk,
        }
    )


def train_regression_suite(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    ridge_alpha: float = 1.0,
) -> Dict[str, object]:
    """Train and benchmark multiple regression pipelines on held-out test split."""
    X = df[FEATURE_COLUMNS]
    y = df["final_score"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    specs = {
        "Linear Regression": LinearRegression(),
        f"Ridge (α={ridge_alpha})": Ridge(alpha=ridge_alpha, random_state=random_state),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=8, random_state=random_state),
        "Random Forest": RandomForestRegressor(n_estimators=120, max_depth=8, random_state=random_state),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=3, random_state=random_state),
    }

    metrics_rows = []
    fitted_models = {}
    predictions = {}

    for name, est in specs.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")

        fitted_models[name] = pipe
        predictions[name] = preds
        metrics_rows.append(
            {
                "Model": name,
                "MAE": round(float(mean_absolute_error(y_test, preds)), 3),
                "RMSE": round(float(mean_squared_error(y_test, preds) ** 0.5), 3),
                "Test R²": round(float(r2_score(y_test, preds)), 4),
                "5-Fold CV R²": f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}",
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("Test R²", ascending=False).reset_index(drop=True)
    return {
        "X_test": X_test,
        "y_test": y_test,
        "models": fitted_models,
        "predictions": predictions,
        "metrics_df": metrics_df,
    }


def train_classification_suite(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    decision_threshold: float = 0.5,
) -> Dict[str, object]:
    """Train and benchmark multiple binary classifiers for synthetic at-risk detection."""
    X = df[FEATURE_COLUMNS]
    y = df["at_risk"]

    # Ensure stratified split succeeds even if one class is rare
    stratify_y = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )

    specs = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, random_state=random_state),
        "SVC (RBF)": CalibratedClassifierCV(SVC(kernel="rbf", random_state=random_state), ensemble=False, cv=3),
    }

    metrics_rows = []
    fitted_models = {}
    probabilities = {}
    roc_curves = {}
    pr_curves = {}
    conf_matrices = {}

    for name, est in specs.items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= decision_threshold).astype(int)

        fitted_models[name] = pipe
        probabilities[name] = probs
        conf_matrices[name] = confusion_matrix(y_test, preds, labels=[0, 1])

        has_both_classes = y_test.nunique() > 1
        auc_val = float(roc_auc_score(y_test, probs)) if has_both_classes else float("nan")
        if has_both_classes:
            fpr, tpr, _ = roc_curve(y_test, probs)
            prec_c, rec_c, _ = precision_recall_curve(y_test, probs)
            roc_curves[name] = (fpr, tpr, auc_val)
            pr_curves[name] = (rec_c, prec_c)

        metrics_rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, preds)), 3),
                "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 3),
                "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 3),
                "F1-Score": round(float(f1_score(y_test, preds, zero_division=0)), 3),
                "ROC-AUC": round(auc_val, 3) if not np.isnan(auc_val) else None,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    return {
        "X_test": X_test,
        "y_test": y_test,
        "models": fitted_models,
        "probabilities": probabilities,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "conf_matrices": conf_matrices,
        "metrics_df": metrics_df,
    }


def extract_feature_importance(pipe) -> pd.DataFrame:
    """Extract normalized importance or absolute standardized coefficients from a fitted pipeline."""
    est = pipe.steps[-1][1]
    if hasattr(est, "feature_importances_"):
        raw = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        coef = np.asarray(est.coef_, dtype=float).ravel()
        raw = np.abs(coef)
    else:
        raw = np.zeros(len(FEATURE_COLUMNS), dtype=float)

    total = raw.sum()
    norm = (raw / total * 100.0) if total > 0 else raw
    return (
        pd.DataFrame({"Feature": FEATURE_COLUMNS, "Relative Importance (%)": np.round(norm, 2)})
        .sort_values("Relative Importance (%)", ascending=False)
        .reset_index(drop=True)
    )


def score_batch_dataframe(
    input_df: pd.DataFrame,
    reg_pipe,
    clf_pipe,
    threshold: float = 0.5,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Score an uploaded DataFrame with missing-column validation."""
    missing = [c for c in FEATURE_COLUMNS if c not in input_df.columns]
    if missing:
        return None, f"Missing required feature columns: {', '.join(missing)}"
    out = input_df.copy()
    feats = out[FEATURE_COLUMNS]
    out["predicted_score"] = np.round(reg_pipe.predict(feats), 2)
    probs = clf_pipe.predict_proba(feats)[:, 1]
    out["at_risk_probability"] = np.round(probs, 3)
    out["predicted_at_risk"] = (probs >= threshold).astype(int)
    return out, None
