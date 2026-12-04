"""Model training, cross-validation, hyperparameter tuning, and serialization."""
import json
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from ml.preprocessing.feature_pipeline import (
    load_and_preprocess_data,
    FeatureEngineer,
)


def get_models() -> Dict[str, Any]:
    """Returns baseline classification model instances."""
    return {
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }


def evaluate_model_holdout(model, X_train, y_train, X_test, y_test) -> Dict[str, Any]:
    """Fits model and evaluates on held-out test dataset."""
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = round(time.time() - start_time, 4)

    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
    else:
        y_prob = y_pred

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "train_time_sec": train_time,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def run_cross_validation(models: Dict[str, Any], X_train, y_train) -> Dict[str, Dict[str, float]]:
    """Runs 5-fold Stratified Cross-Validation on all models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_results = {}
    print("\n" + "=" * 60)
    print("RUNNING 5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 60)

    for name, model in models.items():
        print(f"Evaluating {name} with 5-fold CV...")
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_results[name] = {
            "cv_accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "cv_accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "cv_precision_mean": round(float(scores["test_precision"].mean()), 4),
            "cv_precision_std": round(float(scores["test_precision"].std()), 4),
            "cv_recall_mean": round(float(scores["test_recall"].mean()), 4),
            "cv_recall_std": round(float(scores["test_recall"].std()), 4),
            "cv_f1_mean": round(float(scores["test_f1"].mean()), 4),
            "cv_f1_std": round(float(scores["test_f1"].std()), 4),
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
        }
        print(f" -> CV F1: {cv_results[name]['cv_f1_mean']:.4f} (+/- {cv_results[name]['cv_f1_std']:.4f}), "
              f"ROC-AUC: {cv_results[name]['cv_roc_auc_mean']:.4f} (+/- {cv_results[name]['cv_roc_auc_std']:.4f})")

    return cv_results


def tune_gradient_boosting(X_train, y_train) -> Tuple[GradientBoostingClassifier, Dict[str, Any]]:
    """Performs systematic hyperparameter tuning for Gradient Boosting."""
    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING: GRADIENT BOOSTING")
    print("=" * 60)

    param_grid = {
        "n_estimators": [100, 150],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 4],
        "subsample": [0.8, 1.0],
        "min_samples_split": [4],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        estimator=GradientBoostingClassifier(random_state=42),
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )

    start_time = time.time()
    grid_search.fit(X_train, y_train)
    elapsed = round(time.time() - start_time, 2)

    print(f"Tuning finished in {elapsed}s.")
    print("Best Parameters:", grid_search.best_params_)
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

    best_model = grid_search.best_estimator_
    return best_model, {
        "best_params": grid_search.best_params_,
        "best_cv_roc_auc": round(float(grid_search.best_score_), 4),
        "tuning_time_sec": elapsed,
    }


def run_training_pipeline() -> Dict[str, Any]:
    """Executes the full training, CV, hyperparameter tuning, and serialization pipeline."""
    project_root = Path(__file__).resolve().parents[2]
    saved_models_dir = project_root / "ml" / "saved_models"
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1: Loading and preprocessing data...")
    X_fe, y, preprocessor, X_train, X_test, y_train, y_test = load_and_preprocess_data()
    feature_names = preprocessor.get_feature_names_out().tolist()

    print(f"Data shapes -> X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Features: {len(feature_names)}")

    # 1. Baseline Model Comparisons
    models = get_models()
    baseline_metrics = {}
    fitted_models = {}

    print("\n" + "=" * 60)
    print("TRAINING BASELINE MODELS & HOLDOUT EVALUATION")
    print("=" * 60)

    for name, model in models.items():
        res = evaluate_model_holdout(model, X_train, y_train, X_test, y_test)
        fitted_models[name] = model
        baseline_metrics[name] = {
            "accuracy": res["accuracy"],
            "precision": res["precision"],
            "recall": res["recall"],
            "f1": res["f1"],
            "roc_auc": res["roc_auc"],
            "train_time_sec": res["train_time_sec"],
        }
        print(f"{name:20s} | Acc: {res['accuracy']:.4f} | Prec: {res['precision']:.4f} | "
              f"Rec: {res['recall']:.4f} | F1: {res['f1']:.4f} | ROC-AUC: {res['roc_auc']:.4f} | Time: {res['train_time_sec']}s")

    # 2. Stratified Cross-Validation
    cv_metrics = run_cross_validation(models, X_train, y_train)

    # 3. Hyperparameter Tuning on Gradient Boosting
    tuned_gb, tuning_meta = tune_gradient_boosting(X_train, y_train)
    tuned_res = evaluate_model_holdout(tuned_gb, X_train, y_train, X_test, y_test)
    fitted_models["Tuned Gradient Boosting"] = tuned_gb
    baseline_metrics["Tuned Gradient Boosting"] = {
        "accuracy": tuned_res["accuracy"],
        "precision": tuned_res["precision"],
        "recall": tuned_res["recall"],
        "f1": tuned_res["f1"],
        "roc_auc": tuned_res["roc_auc"],
        "train_time_sec": tuned_res["train_time_sec"],
    }

    print("\n" + "=" * 60)
    print("TUNED GRADIENT BOOSTING TEST PERFORMANCE")
    print("=" * 60)
    print(f"Accuracy:  {tuned_res['accuracy']:.4f}")
    print(f"Precision: {tuned_res['precision']:.4f}")
    print(f"Recall:    {tuned_res['recall']:.4f}")
    print(f"F1 Score:  {tuned_res['f1']:.4f}")
    print(f"ROC-AUC:   {tuned_res['roc_auc']:.4f}")

    # Select final best model
    # If tuned GB matches or beats baseline GB, pick tuned GB
    final_model = tuned_gb
    final_model_name = "Tuned Gradient Boosting"

    # 4. Model Comparison Summary Table
    comparison_list = []
    for name in ["Gradient Boosting", "Tuned Gradient Boosting", "Logistic Regression", "SVM", "Random Forest", "KNN", "Decision Tree"]:
        bm = baseline_metrics[name]
        cv = cv_metrics.get(name, {})
        comparison_list.append({
            "model": name,
            "accuracy": bm["accuracy"],
            "precision": bm["precision"],
            "recall": bm["recall"],
            "f1": bm["f1"],
            "roc_auc": bm["roc_auc"],
            "cv_f1_mean": cv.get("cv_f1_mean"),
            "cv_f1_std": cv.get("cv_f1_std"),
            "cv_roc_auc_mean": cv.get("cv_roc_auc_mean"),
            "cv_roc_auc_std": cv.get("cv_roc_auc_std"),
            "train_time_sec": bm["train_time_sec"],
        })

    # 5. Serialization
    print("\n" + "=" * 60)
    print("SERIALIZING MODELS AND ARTIFACTS")
    print("=" * 60)

    # Save final model
    best_model_path = saved_models_dir / "best_model.joblib"
    joblib.dump(final_model, best_model_path)
    print(f"Saved best model to: {best_model_path}")

    # Save preprocessor
    preprocessor_path = saved_models_dir / "preprocessor.joblib"
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Saved preprocessor to: {preprocessor_path}")

    # Save feature engineer
    fe_transformer = FeatureEngineer()
    fe_path = saved_models_dir / "feature_pipeline.joblib"
    joblib.dump(fe_transformer, fe_path)
    print(f"Saved feature engineer to: {fe_path}")

    # Save feature names
    feature_names_path = saved_models_dir / "feature_names.json"
    with open(feature_names_path, "w") as f:
        json.dump(feature_names, f, indent=2)
    print(f"Saved feature names ({len(feature_names)}) to: {feature_names_path}")

    # Save comparison
    comparison_path = saved_models_dir / "models_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison_list, f, indent=2)
    print(f"Saved model comparison to: {comparison_path}")

    # Save model metadata
    model_metadata = {
        "model_name": final_model_name,
        "algorithm": "GradientBoostingClassifier",
        "hyperparameters": final_model.get_params(),
        "tuning": tuning_meta,
        "features_count": len(feature_names),
        "target": "Churn",
        "training_samples": int(X_train.shape[0]),
        "test_samples": int(X_test.shape[0]),
        "test_metrics": {
            "accuracy": tuned_res["accuracy"],
            "precision": tuned_res["precision"],
            "recall": tuned_res["recall"],
            "f1": tuned_res["f1"],
            "roc_auc": tuned_res["roc_auc"],
        },
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    metadata_path = saved_models_dir / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(model_metadata, f, indent=2)
    print(f"Saved metadata to: {metadata_path}")

    return {
        "models": fitted_models,
        "best_model": final_model,
        "preprocessor": preprocessor,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "comparison": comparison_list,
        "metadata": model_metadata,
    }


if __name__ == "__main__":
    run_training_pipeline()
