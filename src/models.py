"""Keras model architectures (ANN, CNN, LSTM) for sentiment analysis."""

from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def _output_head_config(num_classes: int) -> tuple[int, str, str]:
    """Return (units, activation, loss) based on binary vs multiclass setup."""
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if num_classes == 2:
        return 1, "sigmoid", "binary_crossentropy"
    return num_classes, "softmax", "sparse_categorical_crossentropy"


def _compile_model(
    model: tf.keras.Model,
    loss: str,
    learning_rate: float,
) -> tf.keras.Model:
    """Compile a Keras classification model with Adam and accuracy metric."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def build_ann_model(
    input_dim: int,
    num_classes: int,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a feed-forward ANN operating on fixed-length TF-IDF vectors."""
    units, activation, loss = _output_head_config(num_classes)
    inputs = layers.Input(shape=(input_dim,), name="tfidf_input")
    x = layers.Dense(128, activation="relu", name="dense_1")(inputs)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x = layers.Dense(64, activation="relu", name="dense_2")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    outputs = layers.Dense(units, activation=activation, name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="ANN_Sentiment")
    return _compile_model(model, loss=loss, learning_rate=learning_rate)


def build_cnn_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 128,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a 1D CNN model operating on padded token ID sequences."""
    units, activation, loss = _output_head_config(num_classes)
    inputs = layers.Input(shape=(max_len,), dtype="int32", name="token_sequence_input")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name="embedding",
    )(inputs)
    x = layers.Conv1D(
        filters=128,
        kernel_size=5,
        activation="relu",
        padding="same",
        name="conv1d",
    )(x)
    x = layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    x = layers.Dense(64, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    outputs = layers.Dense(units, activation=activation, name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="CNN_Sentiment")
    return _compile_model(model, loss=loss, learning_rate=learning_rate)


def build_lstm_model(
    vocab_size: int,
    max_len: int,
    num_classes: int,
    embedding_dim: int = 128,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build an LSTM model operating on padded token ID sequences."""
    units, activation, loss = _output_head_config(num_classes)
    inputs = layers.Input(shape=(max_len,), dtype="int32", name="token_sequence_input")
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        mask_zero=True,
        name="embedding",
    )(inputs)
    x = layers.LSTM(64, dropout=0.2, name="lstm")(x)
    x = layers.Dense(64, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    outputs = layers.Dense(units, activation=activation, name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="LSTM_Sentiment")
    return _compile_model(model, loss=loss, learning_rate=learning_rate)
