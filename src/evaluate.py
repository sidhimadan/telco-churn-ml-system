"""Validation metrics and figures; no fitting or automatic test-set evaluation.

Positive class is churn=1. Average Precision (AP) is calculated using
average_precision_score, not trapezoidal integration of the precision-recall
curve. Brier score is the mean squared error of churn probabilities (lower is
better); it is a probability-quality measure, not proof of calibration.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline


MODEL_LABELS = {
    "dummy_prior": "Dummy (prior)",
    "logistic_unweighted": "Logistic regression",
    "logistic_balanced": "Logistic regression (balanced)",
    "forest_unweighted": "Random forest",
    "forest_balanced": "Random forest (balanced)",
}


def predict_churn_probability(pipeline: Pipeline, features) -> np.ndarray:
    """Predict through the full pipeline and find class 1 by label, not position."""
    classes = np.asarray(pipeline.classes_)
    positive_columns = np.flatnonzero(classes == 1)
    if classes.ndim != 1 or len(positive_columns) != 1:
        raise ValueError("The fitted classifier must contain the positive class 1.")
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=float)
    if probabilities.shape != (len(features), len(classes)):
        raise ValueError("predict_proba returned unexpected dimensions.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must be finite and between 0 and 1.")
    if not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Class probabilities must sum to 1 for every record.")
    return probabilities[:, positive_columns[0]]


def evaluate_predictions(y_true, probabilities, threshold: float = 0.5) -> dict:
    """Calculate binary churn metrics with explicit, consistent conventions.

    Ranking metrics use probabilities. Predictions use probability >= threshold.
    Both classes must occur in y_true for the requested ranking comparison.
    Undefined precision/F1 components are explicitly assigned zero, not hidden
    by warnings. The confusion matrix order is [[TN, FP], [FN, TP]].
    """
    target = np.asarray(y_true)
    probability = np.asarray(probabilities, dtype=float)
    if target.ndim != 1 or probability.ndim != 1 or target.shape != probability.shape:
        raise ValueError("Labels and probabilities must be matching one-dimensional arrays.")
    if set(target.tolist()) != {0, 1}:
        raise ValueError("Evaluation requires both binary target classes 0 and 1.")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Churn probabilities must be finite and between 0 and 1.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    predictions = (probability >= threshold).astype(int)
    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "average_precision": float(average_precision_score(target, probability)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "precision": float(precision_score(target, predictions, pos_label=1, zero_division=0)),
        "recall": float(recall_score(target, predictions, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(target, predictions, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(target, predictions)),
        "brier_score": float(brier_score_loss(target, probability, pos_label=1)),
        "threshold": float(threshold),
        "confusion_matrix": matrix.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def save_validation_figures(y_true, probabilities_by_model: dict, output_dir: Path) -> None:
    """Save three 300-DPI validation figures, always using threshold 0.5."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(probabilities_by_model, plt.get_cmap("tab10").colors))
    metrics = {
        name: evaluate_predictions(y_true, probability)
        for name, probability in probabilities_by_model.items()
    }
    with plt.rc_context({"font.size": 10, "axes.grid": True}):
        fig, axis = plt.subplots(figsize=(9, 6), layout="constrained")
        for name, probability in probabilities_by_model.items():
            precision, recall, _ = precision_recall_curve(y_true, probability, pos_label=1)
            axis.step(recall, precision, where="post", color=colors[name],
                      label=f"{MODEL_LABELS.get(name, name)} (AP={metrics[name]['average_precision']:.3f})")
        axis.axhline(np.mean(y_true), color="grey", linestyle="--", label="Validation churn prevalence")
        axis.set(xlabel="Churn recall", ylabel="Churn precision", xlim=(0, 1), ylim=(0, 1.03),
                 title="Validation precision–recall curves (Average Precision, not trapezoidal PR-AUC)")
        axis.legend(loc="lower left", fontsize=9)
        fig.savefig(output_dir / "validation_precision_recall_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, axis = plt.subplots(figsize=(9, 6), layout="constrained")
        for name, probability in probabilities_by_model.items():
            fpr, tpr, _ = roc_curve(y_true, probability, pos_label=1)
            axis.plot(fpr, tpr, color=colors[name],
                      label=f"{MODEL_LABELS.get(name, name)} (AUC={metrics[name]['roc_auc']:.3f})")
        axis.plot([0, 1], [0, 1], color="grey", linestyle="--", label="Chance reference")
        axis.set(xlabel="False positive rate", ylabel="True positive rate (churn recall)",
                 xlim=(0, 1), ylim=(0, 1.03), title="Validation ROC curves")
        axis.legend(loc="lower right", fontsize=9)
        fig.savefig(output_dir / "validation_roc_curves.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
        for axis, (name, result) in zip(axes.flat, metrics.items()):
            display = ConfusionMatrixDisplay(np.asarray(result["confusion_matrix"]),
                                             display_labels=["Retained (0)", "Churned (1)"])
            display.plot(ax=axis, colorbar=False, cmap="Blues", values_format="d")
            axis.grid(False)
            axis.set_title(f"{MODEL_LABELS.get(name, name)}\nPrecision={result['precision']:.3f}; recall={result['recall']:.3f}")
        for axis in list(axes.flat)[len(metrics):]:
            axis.set_visible(False)
        fig.suptitle("Validation confusion matrices — probability ≥ 0.5", fontsize=15)
        fig.savefig(output_dir / "validation_confusion_matrices.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
