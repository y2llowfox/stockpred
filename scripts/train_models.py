#!/usr/bin/env python3
"""CLI script to train LSTM and XGBoost models for Korean stock prediction."""

import argparse
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config.settings import (
    TICKERS, MODEL_DIR, TRAIN_RATIO, VAL_RATIO, LSTM_WINDOW, LSTM_EPOCHS,
)
from src.data_collection.stock_data import StockDataCollector
from src.preprocessing.data_cleaner import DataCleaner
from src.preprocessing.feature_engineer import FeatureEngineer
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostPriceModel
from src.models.ensemble import EnsemblePredictor

warnings.filterwarnings("ignore", category=FutureWarning)


class ModelTrainer:
    """Orchestrates data loading, feature engineering, and model training."""

    def __init__(self):
        self.collector = StockDataCollector()
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()

    def _prepare_data(self, ticker_code: str):
        """Load raw data, clean, engineer features, and split."""
        df = self.collector.load_raw(ticker_code)
        df = self.cleaner.clean(df)
        df = self.engineer.build_features(df)

        # Target: next-day return (percentage change)
        df["target"] = df["Close"].pct_change().shift(-1)
        df = df.dropna()

        feature_cols = [c for c in df.columns if c != "target"]
        X = df[feature_cols].values
        y = df["target"].values

        n = len(X)
        train_end = int(n * TRAIN_RATIO)
        val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

        return (
            X[:train_end], y[:train_end],
            X[train_end:val_end], y[train_end:val_end],
            X[val_end:], y[val_end:],
            feature_cols,
        )

    @staticmethod
    def _create_sequences(X, y, window):
        """Create sliding-window sequences for LSTM."""
        Xs, ys = [], []
        for i in range(window, len(X)):
            Xs.append(X[i - window:i])
            ys.append(y[i])
        return np.array(Xs), np.array(ys)

    def train_lstm(self, ticker_code: str, epochs: int = None):
        """Train an LSTM model and return validation metrics."""
        X_train, y_train, X_val, y_val, X_test, y_test, _ = self._prepare_data(ticker_code)

        # Normalise features per column (fit on train)
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0) + 1e-8
        X_train_n = (X_train - mean) / std
        X_val_n = (X_val - mean) / std
        X_test_n = (X_test - mean) / std

        Xt, yt = self._create_sequences(X_train_n, y_train, LSTM_WINDOW)
        Xv, yv = self._create_sequences(X_val_n, y_val, LSTM_WINDOW)
        Xte, yte = self._create_sequences(X_test_n, y_test, LSTM_WINDOW)

        n_features = Xt.shape[2]
        model = LSTMModel(n_features)
        model.build()

        if epochs is not None:
            import config.settings as s
            original_epochs = s.LSTM_EPOCHS
            s.LSTM_EPOCHS = epochs

        model.train(Xt, yt, Xv, yv)

        if epochs is not None:
            s.LSTM_EPOCHS = original_epochs

        # Evaluate on test
        preds = model.predict(Xte)
        mse = float(np.mean((preds - yte) ** 2))
        mae = float(np.mean(np.abs(preds - yte)))

        # Save
        save_path = str(MODEL_DIR / f"{ticker_code}_lstm.keras")
        model.save(save_path)

        return {"mse": mse, "mae": mae, "path": save_path}

    def train_xgboost(self, ticker_code: str):
        """Train an XGBoost model and return validation metrics."""
        X_train, y_train, X_val, y_val, X_test, y_test, _ = self._prepare_data(ticker_code)

        model = XGBoostPriceModel()
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_test)
        mse = float(np.mean((preds - y_test) ** 2))
        mae = float(np.mean(np.abs(preds - y_test)))

        save_path = str(MODEL_DIR / f"{ticker_code}_xgboost.joblib")
        model.save(save_path)

        return {"mse": mse, "mae": mae, "path": save_path}


def main():
    parser = argparse.ArgumentParser(
        description="Train LSTM and/or XGBoost models for Korean stock prediction."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default="all",
        help='Ticker code (e.g. "005930") or "all" for all configured tickers.',
    )
    parser.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Skip LSTM training.",
    )
    parser.add_argument(
        "--skip-xgboost",
        action="store_true",
        help="Skip XGBoost training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override LSTM training epochs.",
    )
    args = parser.parse_args()

    trainer = ModelTrainer()

    if args.ticker.lower() == "all":
        codes = list(TICKERS.values())
    else:
        codes = [args.ticker]

    # Optionally load sentiment analyzer (non-critical)
    sentiment_analyzer = None
    try:
        from src.sentiment.news_sentiment import NewsSentimentAnalyzer
        sentiment_analyzer = NewsSentimentAnalyzer()
        print("[INFO] Sentiment analyzer loaded.")
    except Exception:
        print("[INFO] Sentiment analyzer not available, skipping sentiment features.")

    for code in codes:
        name = next((n for n, c in TICKERS.items() if c == code), code)
        print(f"\n{'='*60}")
        print(f"Training models for {name} ({code})")
        print(f"{'='*60}")

        if not args.skip_lstm:
            print("\n--- LSTM ---")
            try:
                metrics = trainer.train_lstm(code, epochs=args.epochs)
                print(f"  Test MSE : {metrics['mse']:.4f}")
                print(f"  Test MAE : {metrics['mae']:.4f}")
                print(f"  Saved    : {metrics['path']}")
            except Exception as e:
                print(f"  LSTM training failed: {e}")

        if not args.skip_xgboost:
            print("\n--- XGBoost ---")
            try:
                metrics = trainer.train_xgboost(code)
                print(f"  Test MSE : {metrics['mse']:.4f}")
                print(f"  Test MAE : {metrics['mae']:.4f}")
                print(f"  Saved    : {metrics['path']}")
            except Exception as e:
                print(f"  XGBoost training failed: {e}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
