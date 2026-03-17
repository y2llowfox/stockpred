"""Bidirectional LSTM 가격 예측 모델."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    LSTM_UNITS_1, LSTM_UNITS_2, LSTM_DROPOUT, LSTM_DENSE,
    LSTM_EPOCHS, LSTM_BATCH_SIZE, LSTM_PATIENCE, LSTM_LR, LSTM_WINDOW,
)

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Bidirectional, LSTM, Dense, Dropout, Input,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


class LSTMModel:
    """Bidirectional LSTM for stock price regression.

    Architecture
    ------------
    Input(batch, 60, n_features)
      -> Bidirectional LSTM(128, return_sequences=True)
      -> Dropout(0.3)
      -> Bidirectional LSTM(64)
      -> Dropout(0.3)
      -> Dense(32, relu)
      -> Dense(1)
    """

    def __init__(self, n_features: int):
        self.n_features = n_features
        self.model: tf.keras.Model | None = None

    # ------------------------------------------------------------------ #
    # Build
    # ------------------------------------------------------------------ #
    def build(self) -> tf.keras.Model:
        """Build and compile the Bidirectional LSTM model."""
        self.model = Sequential([
            Input(shape=(LSTM_WINDOW, self.n_features)),
            Bidirectional(LSTM(LSTM_UNITS_1, return_sequences=True)),
            Dropout(LSTM_DROPOUT),
            Bidirectional(LSTM(LSTM_UNITS_2, return_sequences=False)),
            Dropout(LSTM_DROPOUT),
            Dense(LSTM_DENSE, activation='relu'),
            Dense(1),
        ])

        self.model.compile(
            optimizer=Adam(learning_rate=LSTM_LR),
            loss='mse',
            metrics=['mae'],
        )
        return self.model

    # ------------------------------------------------------------------ #
    # Train
    # ------------------------------------------------------------------ #
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ):
        """Train the model and return the Keras History object."""
        if self.model is None:
            self.build()

        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=LSTM_PATIENCE,
                restore_best_weights=True,
                verbose=1,
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=LSTM_PATIENCE // 2,
                min_lr=1e-6,
                verbose=1,
            ),
        ]

        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH_SIZE,
            callbacks=callbacks,
            verbose=1,
        )
        return history

    # ------------------------------------------------------------------ #
    # Predict
    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions as a 1-D array."""
        if self.model is None:
            raise RuntimeError("Model has not been built or loaded.")
        preds = self.model.predict(X, verbose=0)
        return preds.flatten()

    # ------------------------------------------------------------------ #
    # Save / Load
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        """Save the Keras model to *path*."""
        if self.model is None:
            raise RuntimeError("No model to save.")
        self.model.save(path)

    def load(self, path: str) -> None:
        """Load a Keras model from *path*."""
        self.model = load_model(path)
        self.n_features = self.model.input_shape[-1]
