"""Web backend serving the Sentiment Analytics Dashboard and model inference API."""

from __future__ import annotations

import json
import mimetypes
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".venv" / ".keras"))

import numpy as np
import pandas as pd
import tensorflow as tf

from main import MODEL_FILES, _decode_probabilities
from src.features import (
    MODELS_DIR,
    load_feature_assets,
    transform_for_ann,
    transform_for_sequence,
)
from src.preprocessing import clean_text

FRONTEND_DIR = PROJECT_ROOT / "frontend"
RAW_CSV_PATH = PROJECT_ROOT / "customer-reviews.csv"
PREPARED_CSV_PATH = PROJECT_ROOT / "dataset" / "customer_reviews.csv"
METRICS_CSV_PATH = PROJECT_ROOT / "results" / "metrics_summary.csv"

DISPLAY_LABELS: dict[str, str] = {
    "positive": "Positive",
    "neutral": "Average",
    "negative": "Negative",
}


class SentimentEngine:
    """Thread-safe container holding loaded Keras models, vectorizers, and baseline stats."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.lock = threading.Lock()
        self.tfidf_vectorizer, self.tokenizer, self.metadata = load_feature_assets(models_dir)
        self.max_len = int(self.metadata["max_len"])
        self.models: dict[str, tf.keras.Model] = {
            key: tf.keras.models.load_model(models_dir / filename)
            for key, filename in MODEL_FILES.items()
        }
        self.baseline = self._compute_baseline_stats()

    def _compute_baseline_stats(self) -> dict[str, Any]:
        """Compute baseline sentiment distribution and category breakdown from the dataset."""
        source_path = RAW_CSV_PATH if RAW_CSV_PATH.exists() else PREPARED_CSV_PATH
        df = pd.read_csv(source_path)
        df["sentiment_norm"] = df["sentiment"].astype(str).str.strip().str.lower()

        total = int(len(df))
        counts = {
            key: int((df["sentiment_norm"] == key).sum())
            for key in ("positive", "neutral", "negative")
        }
        percentages = {
            key: round((counts[key] / total) * 100, 2) if total else 0.0
            for key in ("positive", "neutral", "negative")
        }

        category_tables: dict[str, list[dict[str, Any]]] = {
            "positive": [],
            "neutral": [],
            "negative": [],
        }
        if "category" in df.columns:
            cat_totals = df["category"].value_counts()
            top_categories = cat_totals.head(6).index.tolist()
            for sentiment_key in ("positive", "neutral", "negative"):
                rows = []
                for cat in top_categories:
                    cat_df = df[df["category"] == cat]
                    cat_count = int(len(cat_df))
                    sent_count = int((cat_df["sentiment_norm"] == sentiment_key).sum())
                    pct = round((sent_count / cat_count) * 100, 1) if cat_count else 0.0
                    rows.append({"name": str(cat), "score": pct, "count": sent_count})
                rows.sort(key=lambda r: r["score"], reverse=True)
                category_tables[sentiment_key] = rows

        model_metrics: list[dict[str, Any]] = []
        if METRICS_CSV_PATH.exists():
            model_metrics = pd.read_csv(METRICS_CSV_PATH).to_dict(orient="records")

        return {
            "total_reviews": total,
            "counts": counts,
            "percentages": percentages,
            "category_tables": category_tables,
            "model_metrics": model_metrics,
        }

    def predict(self, review_text: str, model_choice: str = "ann") -> dict[str, Any]:
        """Preprocess text and predict sentiment using one or all loaded models."""
        if model_choice not in {"ann", "cnn", "lstm", "all"}:
            raise ValueError(f"Unsupported model choice: {model_choice}")

        cleaned = clean_text(review_text)
        if not cleaned:
            raise ValueError("Please enter a review with meaningful words.")

        selected_keys = ["ann", "cnn", "lstm"] if model_choice == "all" else [model_choice]
        predictions: dict[str, Any] = {}

        with self.lock:
            ann_input = (
                transform_for_ann([cleaned], self.tfidf_vectorizer)
                if any(k == "ann" for k in selected_keys)
                else None
            )
            seq_input = (
                transform_for_sequence([cleaned], self.tokenizer, self.max_len)
                if any(k in {"cnn", "lstm"} for k in selected_keys)
                else None
            )

            for key in selected_keys:
                model_input = ann_input if key == "ann" else seq_input
                raw_probs = self.models[key].predict(model_input, verbose=0)[0]
                raw_label, confidence, class_probs = _decode_probabilities(
                    np.asarray(raw_probs), self.metadata
                )
                predictions[key] = {
                    "model": key.upper(),
                    "raw_sentiment": raw_label,
                    "rating": DISPLAY_LABELS.get(raw_label, raw_label.title()),
                    "confidence": round(confidence * 100, 2),
                    "probabilities": {
                        DISPLAY_LABELS.get(cls, cls.title()): round(prob * 100, 2)
                        for cls, prob in class_probs.items()
                    },
                    "raw_probabilities": {
                        cls: round(prob * 100, 2) for cls, prob in class_probs.items()
                    },
                }

        primary_key = "ann" if model_choice == "all" else model_choice
        return {
            "raw_review": review_text.strip(),
            "cleaned_review": cleaned,
            "primary_model": primary_key.upper(),
            "primary": predictions[primary_key],
            "predictions": predictions,
        }


def make_handler(engine: SentimentEngine) -> type[BaseHTTPRequestHandler]:
    """Build HTTP request handler bound to the loaded SentimentEngine."""

    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Keep server output concise.
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, rel_path: str) -> None:
            safe_rel = rel_path.lstrip("/") or "index.html"
            target = (FRONTEND_DIR / safe_rel).resolve()
            if not str(target).startswith(str(FRONTEND_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime_type, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "models": list(engine.models.keys())})
                return
            if parsed.path == "/api/baseline":
                self._send_json(HTTPStatus.OK, engine.baseline)
                return
            self._serve_static(parsed.path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
                return

            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len)
            try:
                data = json.loads(raw_body.decode("utf-8"))
                review_text = str(data.get("review", ""))
                model_choice = str(data.get("model", "ann")).lower()
                result = engine.predict(review_text, model_choice=model_choice)
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Prediction failed: {exc}"})

    return DashboardHandler


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the dashboard web server."""
    print("Loading Keras models and feature assets...")
    engine = SentimentEngine()
    server = ThreadingHTTPServer((host, port), make_handler(engine))
    print(f"Sentiment Analytics Dashboard running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
