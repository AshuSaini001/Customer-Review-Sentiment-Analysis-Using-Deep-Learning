"""End-to-end training pipeline for ANN, CNN, and LSTM models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import tensorflow as tf

from src.dataset import PREPARED_DATASET_PATH
from src.features import MODELS_DIR, PreparedFeatures, build_and_save_features
from src.models import build_ann_model, build_cnn_model, build_lstm_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def train_all_models(
    dataset_path: str | Path = PREPARED_DATASET_PATH,
    models_dir: str | Path = MODELS_DIR,
    results_dir: str | Path = RESULTS_DIR,
    epochs: int = 15,
    batch_size: int = 64,
    random_state: int = 42,
) -> tuple[PreparedFeatures, dict[str, Any]]:
    """Prepare shared splits/features, train ANN/CNN/LSTM, and persist artifacts."""
    tf.keras.utils.set_random_seed(random_state)

    features = build_and_save_features(
        dataset_path=dataset_path,
        models_dir=models_dir,
        random_state=random_state,
    )
    meta = features.metadata
    num_classes = int(meta["num_classes"])

    model_specs = [
        (
            "ann",
            build_ann_model(input_dim=int(meta["tfidf_dim"]), num_classes=num_classes),
            features.X_train_tfidf,
            features.X_val_tfidf,
            "ann_model.keras",
        ),
        (
            "cnn",
            build_cnn_model(
                vocab_size=int(meta["vocab_size"]),
                max_len=int(meta["max_len"]),
                num_classes=num_classes,
            ),
            features.X_train_seq,
            features.X_val_seq,
            "cnn_model.keras",
        ),
        (
            "lstm",
            build_lstm_model(
                vocab_size=int(meta["vocab_size"]),
                max_len=int(meta["max_len"]),
                num_classes=num_classes,
            ),
            features.X_train_seq,
            features.X_val_seq,
            "lstm_model.keras",
        ),
    ]

    out_models = Path(models_dir)
    out_results = Path(results_dir)
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)

    training_records: dict[str, Any] = {}

    for key, model, x_train, x_val, filename in model_specs:
        print(f"\n=== Training {key.upper()} ({model.name}) ===")
        model.summary()

        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=1e-4,
            patience=3,
            restore_best_weights=True,
        )

        start = time.perf_counter()
        history = model.fit(
            x_train,
            features.y_train,
            validation_data=(x_val, features.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=2,
        )
        elapsed = round(time.perf_counter() - start, 2)

        model_path = out_models / filename
        model.save(model_path)

        history_dict = {
            metric: [float(v) for v in values]
            for metric, values in history.history.items()
        }
        best_val_acc = max(history_dict.get("val_accuracy", [0.0]))
        training_records[key] = {
            "model_name": model.name,
            "model_file": filename,
            "epochs_ran": len(history_dict.get("loss", [])),
            "training_time_sec": elapsed,
            "best_val_accuracy": round(best_val_acc, 4),
            "history": history_dict,
        }
        print(
            f"Saved {model_path} | epochs={training_records[key]['epochs_ran']} "
            f"| time={elapsed}s | best_val_acc={best_val_acc:.4f}"
        )

    history_path = out_results / "training_history.json"
    history_path.write_text(json.dumps(training_records, indent=2), encoding="utf-8")
    return features, training_records


if __name__ == "__main__":
    train_all_models()
