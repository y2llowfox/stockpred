"""pykrx를 이용한 삼성전자/SK하이닉스 OHLCV 데이터 수집."""

import pandas as pd
from pykrx import stock as pykrx_stock
from datetime import datetime, timedelta
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import TICKERS, RAW_DIR, DATA_YEARS

class StockDataCollector:
    def __init__(self):
        self.tickers = TICKERS

    def collect(self, ticker_code: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """Collect OHLCV data for a single ticker using pykrx."""
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365 * DATA_YEARS)).strftime("%Y%m%d")

        df = pykrx_stock.get_market_ohlcv_by_date(start_date, end_date, ticker_code)
        df.index.name = "Date"
        # pykrx returns Korean columns: 시가,고가,저가,종가,거래량,등락률
        df = df.rename(columns={
            "시가": "Open", "고가": "High", "저가": "Low",
            "종가": "Close", "거래량": "Volume",
        })
        # Drop extra columns (등락률 etc.)
        df = df[["Open", "High", "Low", "Close", "Volume"]]
        # Remove rows where volume is 0 (market closed days)
        df = df[df["Volume"] > 0]
        return df

    def collect_all(self) -> dict[str, pd.DataFrame]:
        """Collect data for all configured tickers."""
        result = {}
        for name, code in self.tickers.items():
            print(f"Collecting {name} ({code})...")
            df = self.collect(code)
            # Save raw data
            path = RAW_DIR / f"{code}_ohlcv.csv"
            df.to_csv(path)
            print(f"  Saved {len(df)} rows to {path}")
            result[name] = df
        return result

    def load_raw(self, ticker_code: str) -> pd.DataFrame:
        """Load previously saved raw data."""
        path = RAW_DIR / f"{ticker_code}_ohlcv.csv"
        return pd.read_csv(path, index_col="Date", parse_dates=True)
