"""14종 기술적 지표 + 래그 피처 + 캘린더 피처 + 감성 피처 12종 생성."""

import pandas as pd
import numpy as np
import ta
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    SMA_WINDOWS, EMA_WINDOWS, RSI_PERIOD,
    MACD_FAST, MACD_SLOW, MACD_SIGNAL,
    STOCH_PERIOD, STOCH_SMOOTH,
    ROC_PERIOD, CCI_PERIOD, WILLIAMS_PERIOD,
    BB_PERIOD, BB_STD, ATR_PERIOD, VOLUME_MA_PERIOD,
)


class FeatureEngineer:
    """Clean OHLCV DataFrame를 받아 기술적 지표·래그·캘린더·감성 피처를 추가."""

    # ── 기술적 지표 (14종) ──────────────────────────────────────

    @staticmethod
    def _add_sma(df: pd.DataFrame) -> pd.DataFrame:
        """SMA(5, 20, 60, 120)"""
        for w in SMA_WINDOWS:
            df[f"SMA_{w}"] = ta.trend.sma_indicator(df["Close"], window=w)
        return df

    @staticmethod
    def _add_ema(df: pd.DataFrame) -> pd.DataFrame:
        """EMA(12, 26)"""
        for w in EMA_WINDOWS:
            df[f"EMA_{w}"] = ta.trend.ema_indicator(df["Close"], window=w)
        return df

    @staticmethod
    def _add_rsi(df: pd.DataFrame) -> pd.DataFrame:
        """RSI(14)"""
        df["RSI"] = ta.momentum.rsi(df["Close"], window=RSI_PERIOD)
        return df

    @staticmethod
    def _add_macd(df: pd.DataFrame) -> pd.DataFrame:
        """MACD(12, 26, 9) — line, signal, histogram"""
        macd = ta.trend.MACD(
            df["Close"],
            window_slow=MACD_SLOW,
            window_fast=MACD_FAST,
            window_sign=MACD_SIGNAL,
        )
        df["MACD"] = macd.macd()
        df["MACD_signal"] = macd.macd_signal()
        df["MACD_hist"] = macd.macd_diff()
        return df

    @staticmethod
    def _add_stochastic(df: pd.DataFrame) -> pd.DataFrame:
        """Stochastic %K / %D"""
        stoch = ta.momentum.StochasticOscillator(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            window=STOCH_PERIOD,
            smooth_window=STOCH_SMOOTH,
        )
        df["Stoch_K"] = stoch.stoch()
        df["Stoch_D"] = stoch.stoch_signal()
        return df

    @staticmethod
    def _add_roc(df: pd.DataFrame) -> pd.DataFrame:
        """ROC(10)"""
        df["ROC"] = ta.momentum.roc(df["Close"], window=ROC_PERIOD)
        return df

    @staticmethod
    def _add_cci(df: pd.DataFrame) -> pd.DataFrame:
        """CCI(20)"""
        df["CCI"] = ta.trend.cci(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            window=CCI_PERIOD,
        )
        return df

    @staticmethod
    def _add_williams(df: pd.DataFrame) -> pd.DataFrame:
        """Williams %R(14)"""
        df["Williams_R"] = ta.momentum.williams_r(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            lbp=WILLIAMS_PERIOD,
        )
        return df

    @staticmethod
    def _add_bollinger(df: pd.DataFrame) -> pd.DataFrame:
        """Bollinger Bands(20, 2) — upper, middle, lower, bandwidth"""
        bb = ta.volatility.BollingerBands(
            close=df["Close"],
            window=BB_PERIOD,
            window_dev=BB_STD,
        )
        df["BB_upper"] = bb.bollinger_hband()
        df["BB_middle"] = bb.bollinger_mavg()
        df["BB_lower"] = bb.bollinger_lband()
        df["BB_bandwidth"] = bb.bollinger_wband()
        return df

    @staticmethod
    def _add_atr(df: pd.DataFrame) -> pd.DataFrame:
        """ATR(14)"""
        df["ATR"] = ta.volatility.average_true_range(
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            window=ATR_PERIOD,
        )
        return df

    @staticmethod
    def _add_obv(df: pd.DataFrame) -> pd.DataFrame:
        """On-Balance Volume"""
        df["OBV"] = ta.volume.on_balance_volume(
            close=df["Close"],
            volume=df["Volume"],
        )
        return df

    @staticmethod
    def _add_volume_ma(df: pd.DataFrame) -> pd.DataFrame:
        """Volume MA(20)"""
        df["Volume_MA"] = ta.trend.sma_indicator(df["Volume"].astype(float), window=VOLUME_MA_PERIOD)
        return df

    # ── 래그 피처 ───────────────────────────────────────────────

    @staticmethod
    def _add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
        """Close returns lag 1-5, volume change lag 1-3."""
        close_ret = df["Close"].pct_change()
        for lag in range(1, 6):
            df[f"close_ret_lag{lag}"] = close_ret.shift(lag)

        vol_chg = df["Volume"].pct_change()
        for lag in range(1, 4):
            df[f"vol_chg_lag{lag}"] = vol_chg.shift(lag)
        return df

    # ── 캘린더 피처 ─────────────────────────────────────────────

    @staticmethod
    def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
        """day_of_week, month, is_month_end."""
        idx = pd.DatetimeIndex(df.index)
        df["day_of_week"] = idx.dayofweek
        df["month"] = idx.month
        df["is_month_end"] = idx.is_month_end.astype(int)
        return df

    # ── 감성 피처 12종 ──────────────────────────────────────────

    @staticmethod
    def _add_sentiment_features(df: pd.DataFrame, sentiment_daily: pd.DataFrame | None = None) -> pd.DataFrame:
        """감성 파생 피처 12종 추가.

        Parameters
        ----------
        df : OHLCV+기술지표 DataFrame (DatetimeIndex)
        sentiment_daily : 일별 감성 DataFrame with columns:
            date(index or column), sent_avg, sent_ma3, sent_ma5, sent_ma7,
            sent_momentum_1d, sent_momentum_3d, sent_acceleration,
            sent_volume, sent_positive_ratio

        피처 목록:
            sent_avg, sent_ma3, sent_ma5, sent_ma7,
            sent_momentum_1d, sent_momentum_3d, sent_acceleration,
            sent_volume (기사 수, log 스케일),
            sent_positive_ratio,
            sent_divergence (감성 vs 가격 방향 불일치),
            sent_lag1, sent_lag2, sent_lag3
        """
        if sentiment_daily is None or sentiment_daily.empty:
            # 감성 데이터 없으면 0으로 채움
            for col in [
                "sent_avg", "sent_ma3", "sent_ma5", "sent_ma7",
                "sent_momentum_1d", "sent_momentum_3d", "sent_acceleration",
                "sent_volume", "sent_positive_ratio", "sent_divergence",
                "sent_lag1", "sent_lag2", "sent_lag3",
            ]:
                df[col] = 0.0
            return df

        # sentiment_daily 인덱스 정규화
        s_df = sentiment_daily.copy()
        if "date" in s_df.columns:
            s_df["date"] = pd.to_datetime(s_df["date"])
            s_df = s_df.set_index("date")
        s_df.index = pd.to_datetime(s_df.index)

        # 기존 피처 병합
        merge_cols = []
        for col in ["sent_avg", "sent_ma3", "sent_ma5", "sent_ma7",
                     "sent_momentum_1d", "sent_momentum_3d", "sent_acceleration",
                     "sent_volume", "sent_positive_ratio"]:
            if col in s_df.columns:
                merge_cols.append(col)

        if merge_cols:
            df = df.join(s_df[merge_cols], how="left")
            for col in merge_cols:
                df[col] = df[col].ffill().fillna(0.0)

        # 누락된 컬럼 보완
        for col in ["sent_avg", "sent_ma3", "sent_ma5", "sent_ma7",
                     "sent_momentum_1d", "sent_momentum_3d", "sent_acceleration",
                     "sent_volume", "sent_positive_ratio"]:
            if col not in df.columns:
                df[col] = 0.0

        # 감성 vs 가격 다이버전스
        price_dir = np.sign(df["Close"].pct_change())
        sent_dir = np.sign(df["sent_avg"])
        df["sent_divergence"] = (price_dir != sent_dir).astype(float)

        # 래그 피처
        for lag in [1, 2, 3]:
            df[f"sent_lag{lag}"] = df["sent_avg"].shift(lag).fillna(0.0)

        return df

    # ── 통합 빌더 ──────────────────────────────────────────────

    def build_features(
        self,
        df: pd.DataFrame,
        sentiment_daily: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Clean OHLCV DataFrame를 받아 모든 피처를 추가하고 NaN 행 제거 후 반환.

        Parameters
        ----------
        df : pd.DataFrame
            Cleaned OHLCV data with columns [Open, High, Low, Close, Volume]
            and a DatetimeIndex.
        sentiment_daily : pd.DataFrame, optional
            일별 감성 피처 DataFrame (SentimentAggregator.compute_daily_features 결과).

        Returns
        -------
        pd.DataFrame
            원본 OHLCV + 14종 기술적 지표 + 래그 피처 + 캘린더 피처 + 감성 피처 12종.
        """
        df = df.copy()

        # 기술적 지표 (14종)
        df = self._add_sma(df)
        df = self._add_ema(df)
        df = self._add_rsi(df)
        df = self._add_macd(df)
        df = self._add_stochastic(df)
        df = self._add_roc(df)
        df = self._add_cci(df)
        df = self._add_williams(df)
        df = self._add_bollinger(df)
        df = self._add_atr(df)
        df = self._add_obv(df)
        df = self._add_volume_ma(df)

        # 래그 피처
        df = self._add_lag_features(df)

        # 캘린더 피처
        df = self._add_calendar_features(df)

        # 감성 피처 12종
        df = self._add_sentiment_features(df, sentiment_daily)

        # Drop NaN rows from indicator warm-up period
        df = df.dropna()

        return df
