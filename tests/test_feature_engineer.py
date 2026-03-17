"""Tests for the FeatureEngineer class."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.preprocessing.feature_engineer import FeatureEngineer


@pytest.fixture
def synthetic_ohlcv():
    """Create a synthetic OHLCV DataFrame with 100 rows."""
    np.random.seed(42)
    n = 100
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 70000 + np.cumsum(np.random.randn(n) * 500)
    high = close + np.abs(np.random.randn(n) * 300)
    low = close - np.abs(np.random.randn(n) * 300)
    open_ = close + np.random.randn(n) * 200
    volume = np.random.randint(500_000, 2_000_000, size=n).astype(float)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


# The 14 technical indicator columns that build_features must produce.
INDICATOR_COLUMNS = [
    "SMA_5", "SMA_20", "SMA_60", "SMA_120",
    "EMA_12", "EMA_26",
    "RSI",
    "MACD", "MACD_signal", "MACD_hist",
    "Stoch_K", "Stoch_D",
    "ROC",
    "CCI",
    "Williams_R",
    "BB_upper", "BB_middle", "BB_lower", "BB_bandwidth",
    "ATR",
    "OBV",
    "Volume_MA",
]


class TestFeatureEngineer:
    def test_build_features_columns(self, synthetic_ohlcv):
        """build_features should produce all 14 indicator column groups."""
        fe = FeatureEngineer()
        df = fe.build_features(synthetic_ohlcv)

        for col in INDICATOR_COLUMNS:
            assert col in df.columns, f"Missing column: {col}"

    def test_build_features_no_nan(self, synthetic_ohlcv):
        """Output of build_features should contain no NaN values."""
        fe = FeatureEngineer()
        df = fe.build_features(synthetic_ohlcv)

        nan_counts = df.isna().sum()
        cols_with_nan = nan_counts[nan_counts > 0]
        assert cols_with_nan.empty, f"Columns with NaN: {cols_with_nan.to_dict()}"

    def test_feature_ranges(self, synthetic_ohlcv):
        """RSI should be in [0, 100] and BB_bandwidth should be > 0."""
        fe = FeatureEngineer()
        df = fe.build_features(synthetic_ohlcv)

        # RSI in [0, 100]
        assert df["RSI"].min() >= 0, f"RSI min = {df['RSI'].min()}"
        assert df["RSI"].max() <= 100, f"RSI max = {df['RSI'].max()}"

        # BB bandwidth > 0
        assert (df["BB_bandwidth"] > 0).all(), "BB_bandwidth has non-positive values"
