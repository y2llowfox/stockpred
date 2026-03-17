"""Tests for data collection module."""

import os
import sys
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_collection.stock_data import StockDataCollector


class TestStockDataCollector:
    def test_stock_collector_init(self):
        """StockDataCollector should have a tickers dict with expected entries."""
        collector = StockDataCollector()
        assert isinstance(collector.tickers, dict)
        assert len(collector.tickers) > 0
        # Check that known tickers are present
        assert "005930" in collector.tickers.values()
        assert "000660" in collector.tickers.values()

    @patch("src.data_collection.stock_data.pykrx_stock")
    def test_collect_returns_dataframe(self, mock_pykrx):
        """collect() should return a DataFrame with OHLCV columns and DatetimeIndex."""
        # Create mock return data
        dates = pd.date_range("2024-01-02", periods=5, freq="B")
        mock_df = pd.DataFrame(
            {
                "시가": [70000, 70500, 71000, 70800, 71200],
                "고가": [71000, 71500, 72000, 71800, 72200],
                "저가": [69500, 70000, 70500, 70300, 70700],
                "종가": [70500, 71000, 71500, 71200, 71800],
                "거래량": [1000000, 1100000, 1200000, 1050000, 1300000],
            },
            index=dates,
        )
        mock_df.index.name = "날짜"
        mock_pykrx.get_market_ohlcv_by_date.return_value = mock_df

        collector = StockDataCollector()
        df = collector.collect("005930", start_date="20240102", end_date="20240108")

        assert isinstance(df, pd.DataFrame)
        expected_cols = {"Open", "High", "Low", "Close", "Volume"}
        assert expected_cols == set(df.columns)
        assert df.index.name == "Date"
        assert len(df) == 5

    def test_load_raw_file_not_found(self, tmp_path):
        """load_raw() should raise FileNotFoundError for missing files."""
        collector = StockDataCollector()
        with pytest.raises(FileNotFoundError):
            # Use a non-existent ticker code
            collector.load_raw("999999_nonexistent")
