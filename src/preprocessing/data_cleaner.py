"""결측치, 이상치 처리."""

import pandas as pd
import numpy as np

class DataCleaner:
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean OHLCV dataframe."""
        df = df.copy()
        # Forward-fill then back-fill small gaps
        df = df.ffill(limit=5).bfill(limit=2)
        # Remove rows still containing NaN in OHLCV columns
        ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]
        existing = [c for c in ohlcv_cols if c in df.columns]
        df = df.dropna(subset=existing)
        # Cap outliers using IQR on daily returns
        if "Close" in df.columns:
            returns = df["Close"].pct_change()
            q1, q3 = returns.quantile(0.01), returns.quantile(0.99)
            mask = (returns < q1) | (returns > q3)
            # Replace outlier close prices via interpolation
            df.loc[mask, "Close"] = np.nan
            df["Close"] = df["Close"].interpolate(method="linear")
            df = df.dropna(subset=["Close"])
        return df
