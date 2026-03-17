"""Tests for LSTM, XGBoost, and ensemble models."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostPriceModel
from src.models.ensemble import EnsemblePredictor
from config.settings import LSTM_WINDOW


class TestLSTMModel:
    def test_lstm_build_shape(self):
        """Built LSTM model should accept (batch, LSTM_WINDOW, n_features) and output (batch, 1)."""
        n_features = 10
        model = LSTMModel(n_features)
        keras_model = model.build()

        # Check input shape
        assert keras_model.input_shape == (None, LSTM_WINDOW, n_features)
        # Check output shape
        assert keras_model.output_shape == (None, 1)


class TestXGBoostModel:
    def test_xgboost_train_predict(self):
        """XGBoost should train on small data and return predictions of correct shape."""
        np.random.seed(42)
        n_train, n_test, n_features = 200, 50, 5
        X_train = np.random.randn(n_train, n_features)
        y_train = np.random.randn(n_train)
        X_val = np.random.randn(50, n_features)
        y_val = np.random.randn(50)
        X_test = np.random.randn(n_test, n_features)

        model = XGBoostPriceModel(n_estimators=10)
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_test)
        assert preds.shape == (n_test,)
        assert np.isfinite(preds).all()


class TestEnsemble:
    def test_ensemble_weights(self):
        """optimize_weights should return weights that sum to 1 and reduce error."""
        np.random.seed(42)
        n = 100
        actual = np.random.randn(n) * 10 + 100

        # LSTM predictions: actual + small noise
        lstm_preds = actual + np.random.randn(n) * 0.5
        # XGBoost predictions: actual + larger noise
        xgb_preds = actual + np.random.randn(n) * 2.0

        weights = EnsemblePredictor.optimize_weights(lstm_preds, xgb_preds, actual)

        # Weights must sum to 1
        assert abs(weights.sum() - 1.0) < 1e-6

        # Both weights should be in [0, 1]
        assert weights[0] >= -1e-6
        assert weights[1] >= -1e-6

        # LSTM is more accurate, so its weight should be larger
        assert weights[0] > weights[1], (
            f"Expected LSTM weight > XGBoost weight, got {weights}"
        )
