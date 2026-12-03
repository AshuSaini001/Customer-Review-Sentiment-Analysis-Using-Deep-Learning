"""CLI and interactive inference entrypoint for Customer Review Sentiment Analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.features import (
    MODELS_DIR,
    load_feature_assets,
    transform_for_ann,
    transform_for_sequence,
)
from src.preprocessing import clean_text

MODEL_FILES: dict[str, str] = {
    "ann": "ann_model.keras",
    "cnn": "cnn_model.keras",
    "lstm": "lstm_model.keras",
}


def _decode_probabilities(probs: np.ndarray, metadata: dict[str, Any]) -> tuple[str, float, dict[str, float]]:
    """Convert raw model probabilities into (predicted_label, confidence, class_probs)."""
    id_to_label = metadata["id_to_label"]
    num_classes = int(metadata["num_classes"])

    if num_classes == 2:
        pos_prob = float(probs[0])
        neg_prob = 1.0 - pos_prob
        class_probs = {
            id_to_label["0"]: neg_prob,
            id_to_label["1"]: pos_prob,
        }
        pred_id = "1" if pos_prob >= 0.5 else "0"
        pred_label = id_to_label[pred_id]
        confidence = pos_prob if pred_id == "1" else neg_prob
        return pred_label, confidence, class_probs

    class_probs = {
        id_to_label[str(idx)]: float(probs[idx]) for idx in range(num_classes)
    }
    pred_idx = int(np.argmax(probs))
    pred_label = id_to_label[str(pred_idx)]
    confidence = float(probs[pred_idx])
    return pred_label, confidence, class_probs


def predict_review(
    review_text: str,
    model_choice: str = "ann",
    models_dir: str | Path = MODELS_DIR,
) -> dict[str, Any]:
    """Preprocess a review and predict sentiment using one or all saved models."""
    cleaned = clean_text(review_text)
    if not cleaned:
        raise ValueError("Input review contains no meaningful tokens after preprocessing.")

    tfidf_vectorizer, tokenizer, metadata = load_feature_assets(models_dir)
    max_len = int(metadata["max_len"])

    selected_keys = list(MODEL_FILES.keys()) if model_choice == "all" else [model_choice]
    results: dict[str, Any] = {}

    for key in selected_keys:
        model_path = Path(models_dir) / MODEL_FILES[key]
        if not model_path.exists():
            raise FileNotFoundError(
                f"Saved model not found: {model_path}. Run `python -m src.train` first."
            )

        if key == "ann":
            model_input = transform_for_ann([cleaned], tfidf_vectorizer)
        else:
            model_input = transform_for_sequence([cleaned], tokenizer, max_len)

        model = tf.keras.models.load_model(model_path)
        raw_probs = model.predict(model_input, verbose=0)[0]
        label, confidence, class_probs = _decode_probabilities(raw_probs, metadata)
        results[key] = {
            "sentiment": label,
            "confidence": confidence,
            "probabilities": class_probs,
        }

    return {"raw_review": review_text, "cleaned_review": cleaned, "predictions": results}


def _print_prediction(result: dict[str, Any], verbose: bool = False) -> None:
    """Format and display prediction output."""
    if verbose:
        print(f"Cleaned text : {result['cleaned_review']}")
    for model_key, pred in result["predictions"].items():
        line = (
            f"[{model_key.upper()}] Sentiment: {pred['sentiment'].upper()} "
            f"(confidence: {pred['confidence']:.2%})"
        )
        print(line)
        if verbose:
            probs_str = ", ".join(
                f"{cls}: {prob:.2%}" for cls, prob in pred["probabilities"].items()
            )
            print(f"       Probabilities -> {probs_str}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-review or interactive prediction."""
    parser = argparse.ArgumentParser(
        description="Predict customer review sentiment using trained ANN, CNN, or LSTM models."
    )
    parser.add_argument(
        "--review",
        type=str,
        default=None,
        help="Customer review text to classify. Omit to enter interactive mode.",
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["ann", "cnn", "lstm", "all"],
        default="ann",
        help="Model to use for prediction (default: ann).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show cleaned text and per-class probabilities.",
    )
    return parser.parse_args()


def main() -> None:
    """Run CLI prediction or interactive prompt loop."""
    args = parse_args()

    if args.review is not None:
        try:
            output = predict_review(args.review, model_choice=args.model)
            _print_prediction(output, verbose=args.verbose)
        except ValueError as exc:
            print(f"Error: {exc}")
        return

    print(
        f"Customer Review Sentiment Predictor (model={args.model}). "
        "Type a review and press Enter (or 'quit' to exit)."
    )
    while True:
        try:
            user_text = input("\nReview> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_text.lower() in {"quit", "exit", "q"}:
            print("Exiting.")
            break
        if not user_text:
            print("Please enter a non-empty review.")
            continue

        try:
            output = predict_review(user_text, model_choice=args.model)
            _print_prediction(output, verbose=args.verbose)
        except ValueError as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
