"""앙상블 예측기 — LSTM + XGBoost 가중 결합."""

import os
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import ENSEMBLE_DIRECTION_WEIGHTS


class EnsemblePredictor:
    """Weighted ensemble of LSTM and XGBoost predictions."""

    # ------------------------------------------------------------------ #
    # Weight optimisation (price)
    # ------------------------------------------------------------------ #
    @staticmethod
    def optimize_weights(
        lstm_preds: np.ndarray,
        xgb_preds: np.ndarray,
        actual: np.ndarray,
    ) -> np.ndarray:
        """Find optimal [w_lstm, w_xgb] that minimise MSE.

        Weights are constrained to [0, 1] and must sum to 1.
        """
        def _mse(w):
            combined = w[0] * lstm_preds + w[1] * xgb_preds
            return np.mean((combined - actual) ** 2)

        constraints = {'type': 'eq', 'fun': lambda w: w.sum() - 1.0}
        bounds = [(0.0, 1.0), (0.0, 1.0)]
        result = minimize(
            _mse,
            x0=np.array([0.5, 0.5]),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
        )
        return result.x  # [w_lstm, w_xgb]

    # ------------------------------------------------------------------ #
    # Price prediction
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict_price(
        lstm_pred: np.ndarray,
        xgb_pred: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Return weighted price prediction.

        Parameters
        ----------
        weights : array-like of length 2 — [w_lstm, w_xgb].
        """
        weights = np.asarray(weights)
        return weights[0] * lstm_pred + weights[1] * xgb_pred

    # ------------------------------------------------------------------ #
    # Direction prediction
    # ------------------------------------------------------------------ #
    @staticmethod
    def predict_direction(
        xgb_direction_prob: np.ndarray,
        sentiment_score: np.ndarray,
    ) -> np.ndarray:
        """Combine XGBoost direction probability with sentiment score.

        Uses ENSEMBLE_DIRECTION_WEIGHTS from settings (default xgb=0.7,
        sentiment=0.3).  Both inputs should be in [0, 1].

        Returns
        -------
        np.ndarray : combined direction probability in [0, 1].
        """
        w_xgb = ENSEMBLE_DIRECTION_WEIGHTS["xgb"]
        w_sent = ENSEMBLE_DIRECTION_WEIGHTS["sentiment"]
        return w_xgb * np.asarray(xgb_direction_prob) + w_sent * np.asarray(sentiment_score)
