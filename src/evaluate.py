"""Evaluate saved ANN, CNN, and LSTM models on the shared test set and plot results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.dataset import PREPARED_DATASET_PATH
from src.features import (
    MODELS_DIR,
    get_stratified_splits,
    load_feature_assets,
    transform_for_ann,
    transform_for_sequence,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def _predict_classes(model: tf.keras.Model, x_input: np.ndarray, num_classes: int) -> np.ndarray:
    """Predict integer class IDs for either binary or multiclass Keras models."""
    probs = model.predict(x_input, batch_size=256, verbose=0)
    if num_classes == 2:
        return (probs.ravel() >= 0.5).astype(np.int32)
    return np.argmax(probs, axis=1).astype(np.int32)


def _plot_learning_curves(
    training_history: dict[str, Any],
    metric: str,
    title_prefix: str,
    ylabel: str,
    output_path: Path,
) -> None:
    """Save a 1x3 subplot comparing train and validation curves across models."""
    model_order = [("ann", "ANN"), ("cnn", "CNN"), ("lstm", "LSTM")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=False)

    for ax, (key, label) in zip(axes, model_order):
        hist = training_history[key]["history"]
        epochs = range(1, len(hist[metric]) + 1)
        ax.plot(epochs, hist[metric], marker="o", label=f"Train {ylabel}")
        ax.plot(epochs, hist[f"val_{metric}"], marker="s", label=f"Val {ylabel}")
        ax.set_title(f"{label} - {title_prefix}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrices(
    cms: dict[str, np.ndarray],
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save side-by-side confusion matrices for ANN, CNN, and LSTM."""
    model_order = [("ann", "ANN"), ("cnn", "CNN"), ("lstm", "LSTM")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for ax, (key, label) in zip(axes, model_order):
        sns.heatmap(
            cms[key],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_title(f"{label} Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_all_models(
    dataset_path: str | Path = PREPARED_DATASET_PATH,
    models_dir: str | Path = MODELS_DIR,
    results_dir: str | Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Evaluate all three saved models on the common test split and write outputs."""
    in_models = Path(models_dir)
    out_results = Path(results_dir)
    out_results.mkdir(parents=True, exist_ok=True)

    tfidf_vectorizer, tokenizer, metadata = load_feature_assets(in_models)
    _, _, X_test_text, _, _, y_test, classes = get_stratified_splits(
        dataset_path=dataset_path,
        random_state=int(metadata["random_state"]),
    )

    num_classes = int(metadata["num_classes"])
    max_len = int(metadata["max_len"])
    avg_mode = "binary" if num_classes == 2 else "weighted"

    X_test_tfidf = transform_for_ann(X_test_text, tfidf_vectorizer)
    X_test_seq = transform_for_sequence(X_test_text, tokenizer, max_len)

    history_path = out_results / "training_history.json"
    training_history: dict[str, Any] = (
        json.loads(history_path.read_text(encoding="utf-8"))
        if history_path.exists()
        else {}
    )

    eval_specs = [
        ("ann", "ANN", in_models / "ann_model.keras", X_test_tfidf),
        ("cnn", "CNN", in_models / "cnn_model.keras", X_test_seq),
        ("lstm", "LSTM", in_models / "lstm_model.keras", X_test_seq),
    ]

    rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}

    for key, label, model_path, x_test in eval_specs:
        model = tf.keras.models.load_model(model_path)
        y_pred = _predict_classes(model, x_test, num_classes=num_classes)

        acc = float(accuracy_score(y_test, y_pred))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            y_pred,
            average=avg_mode,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred)
        confusion_matrices[key] = cm

        train_time = training_history.get(key, {}).get("training_time_sec", None)
        rows.append(
            {
                "Model": label,
                "Accuracy": round(acc, 4),
                "Precision": round(float(precision), 4),
                "Recall": round(float(recall), 4),
                "F1-Score": round(float(f1), 4),
                "Training Time (s)": train_time,
            }
        )

        print(f"\n=== {label} Test Evaluation ({len(y_test)} samples) ===")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=classes,
                digits=4,
                zero_division=0,
            )
        )
        print("Confusion Matrix:\n", cm)

    summary_df = pd.DataFrame(rows)
    summary_path = out_results / "metrics_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    if training_history:
        _plot_learning_curves(
            training_history,
            metric="accuracy",
            title_prefix="Accuracy Curve",
            ylabel="Accuracy",
            output_path=out_results / "accuracy.png",
        )
        _plot_learning_curves(
            training_history,
            metric="loss",
            title_prefix="Loss Curve",
            ylabel="Loss",
            output_path=out_results / "loss.png",
        )

    _plot_confusion_matrices(
        confusion_matrices,
        class_names=classes,
        output_path=out_results / "confusion_matrix.png",
    )

    print("\n=== Model Comparison Summary ===")
    print(summary_df.to_string(index=False))
    return summary_df


if __name__ == "__main__":
    evaluate_all_models()
