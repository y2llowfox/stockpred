"""ModelTrainer — 전체 학습 파이프라인 오케스트레이터."""

import os
import sys
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    LSTM_WINDOW, MODEL_DIR, RANDOM_SEED,
)
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostPriceModel, XGBoostDirectionModel
from src.models.ensemble import EnsemblePredictor

logger = logging.getLogger(__name__)


class ModelTrainer:
    """End-to-end training pipeline for a single ticker."""

    def __init__(self):
        self.scaler: MinMaxScaler | None = None
        self.lstm_model: LSTMModel | None = None
        self.xgb_price: XGBoostPriceModel | None = None
        self.xgb_dir: XGBoostDirectionModel | None = None
        self.ensemble = EnsemblePredictor()
        self.ensemble_weights: np.ndarray | None = None

    # ================================================================== #
    #  Public entry point
    # ================================================================== #
    def train_all(self, df: pd.DataFrame, ticker_code: str) -> dict:
        """Run full pipeline: split -> scale -> train -> evaluate.

        Parameters
        ----------
        df : DataFrame with feature columns and a ``close`` target column.
             Must be sorted by date ascending (oldest first).
        ticker_code : e.g. ``"005930"`` — used for artifact file names.

        Returns
        -------
        dict with evaluation metrics for every sub-model.
        """
        # ── 1. Time-series split (no shuffle) ─────────────────────────
        train_df, val_df, test_df = self._split(df)
        logger.info(
            "Split sizes — train: %d, val: %d, test: %d",
            len(train_df), len(val_df), len(test_df),
        )

        # ── 2. Separate features / targets ────────────────────────────
        feature_cols = [c for c in df.columns if c != 'close']
        X_train_raw = train_df[feature_cols].values
        y_train_raw = train_df['close'].values
        X_val_raw = val_df[feature_cols].values
        y_val_raw = val_df['close'].values
        X_test_raw = test_df[feature_cols].values
        y_test_raw = test_df['close'].values

        # Direction labels: 1 if price went up, else 0
        y_train_dir = (np.diff(np.concatenate([[y_train_raw[0]], y_train_raw])) > 0).astype(int)[1:]
        y_val_dir = (np.diff(np.concatenate([[y_val_raw[0]], y_val_raw])) > 0).astype(int)[1:]
        y_test_dir = (np.diff(np.concatenate([[y_test_raw[0]], y_test_raw])) > 0).astype(int)[1:]

        # Trim first element for direction (need previous day)
        X_train_dir = X_train_raw[1:]
        X_val_dir = X_val_raw[1:]
        X_test_dir = X_test_raw[1:]

        # ── 3. Scale features ─────────────────────────────────────────
        self.scaler = MinMaxScaler()
        X_train_sc = self.scaler.fit_transform(X_train_raw)
        X_val_sc = self.scaler.transform(X_val_raw)
        X_test_sc = self.scaler.transform(X_test_raw)

        # Scaled versions for direction models
        X_train_dir_sc = self.scaler.transform(X_train_dir)
        X_val_dir_sc = self.scaler.transform(X_val_dir)
        X_test_dir_sc = self.scaler.transform(X_test_dir)

        # Scale target (close) separately for LSTM
        self.target_scaler = MinMaxScaler()
        y_train_sc = self.target_scaler.fit_transform(y_train_raw.reshape(-1, 1)).flatten()
        y_val_sc = self.target_scaler.transform(y_val_raw.reshape(-1, 1)).flatten()
        y_test_sc = self.target_scaler.transform(y_test_raw.reshape(-1, 1)).flatten()

        # ── 4. Create LSTM sequences ──────────────────────────────────
        X_train_seq, y_train_seq = self._create_sequences(X_train_sc, y_train_sc)
        X_val_seq, y_val_seq = self._create_sequences(X_val_sc, y_val_sc)
        X_test_seq, y_test_seq = self._create_sequences(X_test_sc, y_test_sc)

        n_features = X_train_sc.shape[1]

        # ── 5. Train LSTM ─────────────────────────────────────────────
        logger.info("Training LSTM model …")
        self.lstm_model = LSTMModel(n_features=n_features)
        self.lstm_model.build()
        self.lstm_model.train(X_train_seq, y_train_seq, X_val_seq, y_val_seq)

        # LSTM predictions (inverse-scaled)
        lstm_val_pred_sc = self.lstm_model.predict(X_val_seq)
        lstm_test_pred_sc = self.lstm_model.predict(X_test_seq)
        lstm_val_pred = self.target_scaler.inverse_transform(lstm_val_pred_sc.reshape(-1, 1)).flatten()
        lstm_test_pred = self.target_scaler.inverse_transform(lstm_test_pred_sc.reshape(-1, 1)).flatten()

        # ── 6. Train XGBoost price ────────────────────────────────────
        logger.info("Training XGBoost price model …")
        self.xgb_price = XGBoostPriceModel()
        self.xgb_price.train(X_train_sc, y_train_raw, X_val_sc, y_val_raw)
        xgb_val_pred = self.xgb_price.predict(X_val_sc)
        xgb_test_pred = self.xgb_price.predict(X_test_sc)

        # Align XGB predictions to LSTM sequence length (drop first LSTM_WINDOW)
        xgb_val_pred_aligned = xgb_val_pred[LSTM_WINDOW:]
        xgb_test_pred_aligned = xgb_test_pred[LSTM_WINDOW:]
        y_val_aligned = y_val_raw[LSTM_WINDOW:]
        y_test_aligned = y_test_raw[LSTM_WINDOW:]

        # ── 7. Train XGBoost direction ────────────────────────────────
        logger.info("Training XGBoost direction model …")
        self.xgb_dir = XGBoostDirectionModel()
        self.xgb_dir.train(X_train_dir_sc, y_train_dir, X_val_dir_sc, y_val_dir)

        # ── 8. Optimise ensemble weights ──────────────────────────────
        logger.info("Optimising ensemble weights …")
        self.ensemble_weights = self.ensemble.optimize_weights(
            lstm_val_pred, xgb_val_pred_aligned, y_val_aligned,
        )
        logger.info("Ensemble weights — LSTM: %.4f, XGB: %.4f",
                     self.ensemble_weights[0], self.ensemble_weights[1])

        ensemble_test_pred = self.ensemble.predict_price(
            lstm_test_pred, xgb_test_pred_aligned, self.ensemble_weights,
        )

        # ── 9. Direction evaluation ───────────────────────────────────
        xgb_dir_test_prob = self.xgb_dir.predict(X_test_dir_sc)
        xgb_dir_test_label = (xgb_dir_test_prob >= 0.5).astype(int)

        # ── 10. Save artefacts ────────────────────────────────────────
        self._save_artifacts(ticker_code)

        # ── 11. Compute metrics ───────────────────────────────────────
        metrics = {
            "lstm": {
                "mae": float(mean_absolute_error(y_test_aligned, lstm_test_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_aligned, lstm_test_pred))),
                "r2": float(r2_score(y_test_aligned, lstm_test_pred)),
            },
            "xgb_price": {
                "mae": float(mean_absolute_error(y_test_aligned, xgb_test_pred_aligned)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_aligned, xgb_test_pred_aligned))),
                "r2": float(r2_score(y_test_aligned, xgb_test_pred_aligned)),
            },
            "ensemble": {
                "mae": float(mean_absolute_error(y_test_aligned, ensemble_test_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_aligned, ensemble_test_pred))),
                "r2": float(r2_score(y_test_aligned, ensemble_test_pred)),
                "weights": {
                    "lstm": float(self.ensemble_weights[0]),
                    "xgb": float(self.ensemble_weights[1]),
                },
            },
            "xgb_direction": {
                "accuracy": float(accuracy_score(y_test_dir, xgb_dir_test_label)),
                "f1": float(f1_score(y_test_dir, xgb_dir_test_label, zero_division=0)),
            },
            "xgb_price_feature_importance": self.xgb_price.feature_importance(),
        }

        logger.info("Training complete. Metrics: %s", metrics)
        return metrics

    # ================================================================== #
    #  Internal helpers
    # ================================================================== #
    @staticmethod
    def _split(df: pd.DataFrame):
        """Chronological train / val / test split (no shuffle)."""
        n = len(df)
        train_end = int(n * TRAIN_RATIO)
        val_end = train_end + int(n * VAL_RATIO)
        return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]

    @staticmethod
    def _create_sequences(X: np.ndarray, y: np.ndarray):
        """Create sliding-window sequences for the LSTM.

        Parameters
        ----------
        X : scaled feature array (n_samples, n_features)
        y : scaled target array  (n_samples,)

        Returns
        -------
        X_seq : (n_samples - LSTM_WINDOW, LSTM_WINDOW, n_features)
        y_seq : (n_samples - LSTM_WINDOW,)
        """
        X_seq, y_seq = [], []
        for i in range(LSTM_WINDOW, len(X)):
            X_seq.append(X[i - LSTM_WINDOW:i])
            y_seq.append(y[i])
        return np.array(X_seq), np.array(y_seq)

    def _save_artifacts(self, ticker_code: str) -> None:
        """Persist all trained models and scalers."""
        out = MODEL_DIR / ticker_code
        out.mkdir(parents=True, exist_ok=True)

        self.lstm_model.save(str(out / "lstm_model.keras"))
        self.xgb_price.save(str(out / "xgb_price.pkl"))
        self.xgb_dir.save(str(out / "xgb_direction.pkl"))
        joblib.dump(self.scaler, str(out / "feature_scaler.pkl"))
        joblib.dump(self.target_scaler, str(out / "target_scaler.pkl"))
        joblib.dump(self.ensemble_weights, str(out / "ensemble_weights.pkl"))
        logger.info("Artifacts saved to %s", out)
