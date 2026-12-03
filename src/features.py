"""Shared data splitting, feature extraction, and asset persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.dataset import PREPARED_DATASET_PATH, load_dataset
from src.preprocessing import preprocess_series

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_RANDOM_STATE = 42
DEFAULT_TFIDF_MAX_FEATURES = 5000
DEFAULT_VOCAB_SIZE = 10000
DEFAULT_MAX_LEN = 64


@dataclass
class PreparedFeatures:
    """Container holding common splits and model-specific inputs."""

    X_train_text: list[str]
    X_val_text: list[str]
    X_test_text: list[str]
    X_train_tfidf: np.ndarray
    X_val_tfidf: np.ndarray
    X_test_tfidf: np.ndarray
    X_train_seq: np.ndarray
    X_val_seq: np.ndarray
    X_test_seq: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    tfidf_vectorizer: TfidfVectorizer
    tokenizer: tf.keras.preprocessing.text.Tokenizer
    metadata: dict[str, Any]


def get_stratified_splits(
    dataset_path: str | Path = PREPARED_DATASET_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[
    list[str],
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
]:
    """Return common deterministic 70/15/15 stratified text splits and class names."""
    df = load_dataset(dataset_path).copy()
    df["clean_review"] = preprocess_series(df["review"])
    df = df[df["clean_review"].str.len() > 0].reset_index(drop=True)

    texts = df["clean_review"].tolist()
    raw_labels = df["sentiment"].astype(str).str.strip().str.lower().tolist()

    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(raw_labels).astype(np.int32)
    classes = [str(c) for c in label_encoder.classes_]

    X_train_text, X_temp_text, y_train, y_temp = train_test_split(
        texts,
        y_all,
        test_size=0.30,
        stratify=y_all,
        random_state=random_state,
    )
    X_val_text, X_test_text, y_val, y_test = train_test_split(
        X_temp_text,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train_text, X_val_text, X_test_text, y_train, y_val, y_test, classes


def build_and_save_features(
    dataset_path: str | Path = PREPARED_DATASET_PATH,
    models_dir: str | Path = MODELS_DIR,
    random_state: int = DEFAULT_RANDOM_STATE,
    tfidf_max_features: int = DEFAULT_TFIDF_MAX_FEATURES,
    vocab_limit: int = DEFAULT_VOCAB_SIZE,
    max_len: int = DEFAULT_MAX_LEN,
) -> PreparedFeatures:
    """Create common stratified splits, fit train-only features, and save assets."""
    (
        X_train_text,
        X_val_text,
        X_test_text,
        y_train,
        y_val,
        y_test,
        classes,
    ) = get_stratified_splits(dataset_path=dataset_path, random_state=random_state)

    num_classes = len(classes)
    label_to_id = {label: int(idx) for idx, label in enumerate(classes)}
    id_to_label = {str(idx): label for idx, label in enumerate(classes)}

    # 1. ANN Features: TF-IDF fitted strictly on training data
    tfidf_vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train_text).toarray().astype(np.float32)
    X_val_tfidf = tfidf_vectorizer.transform(X_val_text).toarray().astype(np.float32)
    X_test_tfidf = tfidf_vectorizer.transform(X_test_text).toarray().astype(np.float32)

    # 2. CNN & LSTM Features: Tokenizer + padded sequences fitted strictly on training data
    tokenizer = tf.keras.preprocessing.text.Tokenizer(
        num_words=vocab_limit,
        oov_token="<OOV>",
    )
    tokenizer.fit_on_texts(X_train_text)

    X_train_seq = tf.keras.utils.pad_sequences(
        tokenizer.texts_to_sequences(X_train_text),
        maxlen=max_len,
        padding="post",
        truncating="post",
    ).astype(np.int32)
    X_val_seq = tf.keras.utils.pad_sequences(
        tokenizer.texts_to_sequences(X_val_text),
        maxlen=max_len,
        padding="post",
        truncating="post",
    ).astype(np.int32)
    X_test_seq = tf.keras.utils.pad_sequences(
        tokenizer.texts_to_sequences(X_test_text),
        maxlen=max_len,
        padding="post",
        truncating="post",
    ).astype(np.int32)

    effective_vocab_size = min(vocab_limit, len(tokenizer.word_index) + 1)
    classification_mode = "binary" if num_classes == 2 else "multiclass"

    metadata: dict[str, Any] = {
        "classification_mode": classification_mode,
        "num_classes": num_classes,
        "classes": classes,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "random_state": random_state,
        "tfidf_dim": int(X_train_tfidf.shape[1]),
        "tfidf_max_features": tfidf_max_features,
        "vocab_limit": vocab_limit,
        "vocab_size": int(effective_vocab_size),
        "max_len": max_len,
        "split_sizes": {
            "train": int(len(X_train_text)),
            "val": int(len(X_val_text)),
            "test": int(len(X_test_text)),
        },
    }

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_vectorizer, out_dir / "tfidf_vectorizer.joblib")
    (out_dir / "tokenizer.json").write_text(tokenizer.to_json(), encoding="utf-8")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    return PreparedFeatures(
        X_train_text=X_train_text,
        X_val_text=X_val_text,
        X_test_text=X_test_text,
        X_train_tfidf=X_train_tfidf,
        X_val_tfidf=X_val_tfidf,
        X_test_tfidf=X_test_tfidf,
        X_train_seq=X_train_seq,
        X_val_seq=X_val_seq,
        X_test_seq=X_test_seq,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        tfidf_vectorizer=tfidf_vectorizer,
        tokenizer=tokenizer,
        metadata=metadata,
    )


def load_feature_assets(
    models_dir: str | Path = MODELS_DIR,
) -> tuple[TfidfVectorizer, tf.keras.preprocessing.text.Tokenizer, dict[str, Any]]:
    """Load persisted TF-IDF vectorizer, Keras tokenizer, and metadata."""
    in_dir = Path(models_dir)
    tfidf_vectorizer = joblib.load(in_dir / "tfidf_vectorizer.joblib")
    tokenizer_json = (in_dir / "tokenizer.json").read_text(encoding="utf-8")
    tokenizer = tf.keras.preprocessing.text.tokenizer_from_json(tokenizer_json)
    metadata = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
    return tfidf_vectorizer, tokenizer, metadata


def transform_for_ann(
    cleaned_texts: list[str],
    tfidf_vectorizer: TfidfVectorizer,
) -> np.ndarray:
    """Transform preprocessed texts into TF-IDF float32 matrix for ANN."""
    return tfidf_vectorizer.transform(cleaned_texts).toarray().astype(np.float32)


def transform_for_sequence(
    cleaned_texts: list[str],
    tokenizer: tf.keras.preprocessing.text.Tokenizer,
    max_len: int,
) -> np.ndarray:
    """Transform preprocessed texts into padded token ID sequences for CNN/LSTM."""
    sequences = tokenizer.texts_to_sequences(cleaned_texts)
    return tf.keras.utils.pad_sequences(
        sequences,
        maxlen=max_len,
        padding="post",
        truncating="post",
    ).astype(np.int32)


if __name__ == "__main__":
    features = build_and_save_features()
    print("Metadata:", json.dumps(features.metadata, indent=2))
    print("ANN TF-IDF shapes:", features.X_train_tfidf.shape, features.X_val_tfidf.shape, features.X_test_tfidf.shape)
    print("Seq shapes:", features.X_train_seq.shape, features.X_val_seq.shape, features.X_test_seq.shape)
    for split_name, y_split in [("train", features.y_train), ("val", features.y_val), ("test", features.y_test)]:
        counts = pd.Series(y_split).value_counts().sort_index().to_dict()
        print(f"{split_name} class counts:", counts)
