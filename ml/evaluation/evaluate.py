"""Comprehensive model evaluation, visualizations, and metrics export."""
import json
import sys
from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)

from ml.preprocessing.feature_pipeline import load_and_preprocess_data


def run_evaluation() -> Dict[str, Any]:
    """Generates all evaluation plots, reports, and JSON artifacts for frontend and backend."""
    project_root = Path(__file__).resolve().parents[2]
    saved_models_dir = project_root / "ml" / "saved_models"
    figures_dir = project_root / "documentation" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load data and trained models
    X_fe, y, preprocessor, X_train, X_test, y_train, y_test = load_and_preprocess_data()
    best_model_path = saved_models_dir / "best_model.joblib"
    if not best_model_path.exists():
        raise FileNotFoundError("Trained model not found. Run ml/training/train.py first.")

    best_model = joblib.load(best_model_path)
    with open(saved_models_dir / "feature_names.json") as f:
        feature_names = json.load(f)

    with open(saved_models_dir / "models_comparison.json") as f:
        comparison_list = json.load(f)

    # 1. Evaluate Best Model
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    clf_report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = float(auc(fpr, tpr))

    precision_pts, recall_pts, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = float(average_precision_score(y_test, y_prob))

    # Downsample curve points for lightweight JSON transport
    def sample_curve(x_arr, y_arr, n_samples=50):
        idx = np.linspace(0, len(x_arr) - 1, n_samples).astype(int)
        return [{"x": round(float(x_arr[i]), 4), "y": round(float(y_arr[i]), 4)} for i in idx]

    roc_curve_data = sample_curve(fpr, tpr, 60)
    pr_curve_data = sample_curve(recall_pts, precision_pts, 60)

    # 2. Plot: Model Comparison Bar Chart
    comp_df = pd.DataFrame(comparison_list)
    plt.figure(figsize=(11, 5.5))
    bar_width = 0.22
    indices = np.arange(len(comp_df))

    plt.bar(indices - bar_width, comp_df["accuracy"], width=bar_width, label="Accuracy", color="#3b82f6")
    plt.bar(indices, comp_df["f1"], width=bar_width, label="F1 Score", color="#10b981")
    plt.bar(indices + bar_width, comp_df["roc_auc"], width=bar_width, label="ROC-AUC", color="#8b5cf6")

    plt.xlabel("Model", fontweight="bold", labelpad=10)
    plt.ylabel("Score", fontweight="bold")
    plt.title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold", pad=15)
    plt.xticks(indices, comp_df["model"], rotation=20, ha="right")
    plt.ylim(0.4, 1.0)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "10_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Plot: Confusion Matrix Heatmap
    plt.figure(figsize=(6, 5))
    cm_display_labels = ["Retained (No)", "Churned (Yes)"]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=cm_display_labels,
        yticklabels=cm_display_labels,
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title(f"Confusion Matrix – Best Model\n(Accuracy: {clf_report['accuracy']:.2%})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label", fontweight="bold")
    plt.ylabel("True Label", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "11_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Plot: ROC Curve
    plt.figure(figsize=(7, 5.5))
    plt.plot(fpr, tpr, color="#2563eb", lw=2.5, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#9ca3af", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.5000)")
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontweight="bold")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontweight="bold")
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right", frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / "12_roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 5. Plot: Precision-Recall Curve
    plt.figure(figsize=(7, 5.5))
    plt.plot(recall_pts, precision_pts, color="#059669", lw=2.5, label=f"PR Curve (AP = {pr_auc:.4f})")
    plt.xlim([0.0, 1.05])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontweight="bold")
    plt.ylabel("Precision", fontweight="bold")
    plt.title("Precision-Recall (PR) Curve", fontsize=12, fontweight="bold")
    plt.legend(loc="upper right", frameon=True)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / "13_precision_recall_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 6. Feature Importance (from Tree Gini / Split)
    if hasattr(best_model, "feature_importances_"):
        raw_importances = best_model.feature_importances_
    else:
        raw_importances = np.ones(len(feature_names)) / len(feature_names)

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": raw_importances,
    }).sort_values("importance", ascending=False)

    top20_fi = fi_df.head(20).copy()

    plt.figure(figsize=(10, 7.5))
    sns.barplot(
        data=top20_fi,
        x="importance",
        y="feature",
        palette="Blues_r",
    )
    plt.title("Top 20 Features by Model Importance (Gradient Boosting)", fontsize=13, fontweight="bold")
    plt.xlabel("Gini Importance Score", fontweight="bold")
    plt.ylabel("Feature", fontweight="bold")
    plt.tight_layout()
    plt.savefig(figures_dir / "14_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Clean display names for top features
    def clean_feature_label(name: str) -> str:
        name = name.replace("num__", "").replace("cat__", "")
        name = name.replace("_", " ")
        return name

    top_features_list = [
        {
            "feature": f["feature"],
            "clean_name": clean_feature_label(f["feature"]),
            "importance": round(float(f["importance"]), 5),
        }
        for _, f in top20_fi.iterrows()
    ]

    # Save comprehensive evaluation JSON
    eval_metrics = {
        "model_name": "Gradient Boosting (Tuned)",
        "accuracy": round(float(clf_report["accuracy"]), 4),
        "precision": round(float(clf_report["1"]["precision"]), 4),
        "recall": round(float(clf_report["1"]["recall"]), 4),
        "f1_score": round(float(clf_report["1"]["f1-score"]), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "total": int(len(y_test)),
        },
        "classification_report": {
            "0": {
                "precision": round(float(clf_report["0"]["precision"]), 4),
                "recall": round(float(clf_report["0"]["recall"]), 4),
                "f1_score": round(float(clf_report["0"]["f1-score"]), 4),
                "support": int(clf_report["0"]["support"]),
            },
            "1": {
                "precision": round(float(clf_report["1"]["precision"]), 4),
                "recall": round(float(clf_report["1"]["recall"]), 4),
                "f1_score": round(float(clf_report["1"]["f1-score"]), 4),
                "support": int(clf_report["1"]["support"]),
            },
            "macro_avg": {
                "precision": round(float(clf_report["macro avg"]["precision"]), 4),
                "recall": round(float(clf_report["macro avg"]["recall"]), 4),
                "f1_score": round(float(clf_report["macro avg"]["f1-score"]), 4),
            },
            "weighted_avg": {
                "precision": round(float(clf_report["weighted avg"]["precision"]), 4),
                "recall": round(float(clf_report["weighted avg"]["recall"]), 4),
                "f1_score": round(float(clf_report["weighted avg"]["f1-score"]), 4),
            },
        },
        "roc_curve": roc_curve_data,
        "pr_curve": pr_curve_data,
        "top_features": top_features_list,
        "models_comparison": comparison_list,
    }

    eval_json_path = saved_models_dir / "evaluation_metrics.json"
    with open(eval_json_path, "w") as f:
        json.dump(eval_metrics, f, indent=2)

    print(f"\nEvaluation completed! Saved results to {eval_json_path}")
    print(f"Generated figures in {figures_dir}:")
    print(" - 10_model_comparison.png")
    print(" - 11_confusion_matrices.png")
    print(" - 12_roc_curves.png")
    print(" - 13_precision_recall_curves.png")
    print(" - 14_feature_importance.png")

    return eval_metrics


if __name__ == "__main__":
    run_evaluation()
