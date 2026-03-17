"""감성 통합 집계 — 멀티 타임프레임, 게이지 복합 지수, 다이버전스 감지."""

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config.settings import (
    SENTIMENT_TIMEFRAMES,
    SENTIMENT_RECENCY_DECAY_HALFLIFE_HOURS,
    SOURCE_RELIABILITY,
)


class SentimentAggregator:
    """멀티 타임프레임 감성 집계 + 게이지 복합 지수 산출."""

    def __init__(self):
        self.timeframes = SENTIMENT_TIMEFRAMES
        self.halflife_hours = SENTIMENT_RECENCY_DECAY_HALFLIFE_HOURS

    def compute_multi_timeframe(self, sentiment_df: pd.DataFrame) -> dict:
        """각 타임프레임별 감성 요약 통계를 생성.

        Parameters
        ----------
        sentiment_df : DataFrame with columns: date, sentiment_score, [source, reliability_weight]

        Returns
        -------
        dict : {timeframe_name: {avg, article_count, positive_ratio, momentum, volatility}}
        """
        if sentiment_df.empty:
            return {name: self._empty_stats() for name in self.timeframes}

        df = sentiment_df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        now = pd.Timestamp.now()
        result = {}

        for name, days in self.timeframes.items():
            if days == 0:
                # intraday: 오늘 기사만
                cutoff = now.normalize()
            else:
                cutoff = now - timedelta(days=days)

            window = df[df["date"] >= cutoff]
            if window.empty:
                result[name] = self._empty_stats()
                continue

            scores = window["sentiment_score"]
            result[name] = {
                "avg": float(scores.mean()),
                "article_count": len(window),
                "positive_ratio": float((scores > 0).sum() / len(scores)),
                "momentum": self._compute_momentum(window),
                "volatility": float(scores.std()) if len(scores) > 1 else 0.0,
            }

        return result

    def compute_daily_features(self, sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """ML 학습용 일별 감성 피처 DataFrame 생성.

        Returns
        -------
        DataFrame : date(index), sent_avg, sent_ma3, sent_ma5, sent_ma7,
                     sent_momentum_1d, sent_momentum_3d, sent_acceleration,
                     sent_volume, sent_positive_ratio
        """
        if sentiment_df.empty:
            return pd.DataFrame()

        df = sentiment_df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df["date"]):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        df["date_only"] = df["date"].dt.date

        daily = df.groupby("date_only").agg(
            sent_avg=("sentiment_score", "mean"),
            sent_volume=("sentiment_score", "count"),
            sent_positive_ratio=("sentiment_score", lambda s: (s > 0).sum() / len(s)),
        ).reset_index()
        daily = daily.rename(columns={"date_only": "date"})
        daily = daily.sort_values("date").reset_index(drop=True)

        # 이동평균
        for w in [3, 5, 7]:
            daily[f"sent_ma{w}"] = daily["sent_avg"].rolling(window=w, min_periods=1).mean()

        # 모멘텀 (변화율)
        daily["sent_momentum_1d"] = daily["sent_avg"].diff(1)
        daily["sent_momentum_3d"] = daily["sent_avg"].diff(3)

        # 가속도 (2차 미분)
        daily["sent_acceleration"] = daily["sent_momentum_1d"].diff(1)

        # 볼륨 로그 스케일
        daily["sent_volume"] = np.log1p(daily["sent_volume"])

        daily = daily.set_index("date")
        return daily

    def compute_gauge(self, multi_tf: dict) -> float:
        """게이지 복합 지수 산출.

        gauge = 0.4×현재감성 + 0.3×3일이동평균 + 0.2×모멘텀 + 0.1×신뢰도(기사수 기반)
        """
        current = multi_tf.get("intraday", multi_tf.get("1d", self._empty_stats()))
        d3 = multi_tf.get("3d", self._empty_stats())

        current_sent = current["avg"]
        ma3 = d3["avg"]
        momentum = current.get("momentum", 0.0)

        # 신뢰도: 기사 수 기반 (10건 이상이면 1.0, 0건이면 0.0)
        total_articles = sum(tf.get("article_count", 0) for tf in multi_tf.values())
        confidence = min(total_articles / 10.0, 1.0)

        gauge = 0.4 * current_sent + 0.3 * ma3 + 0.2 * momentum + 0.1 * confidence
        return float(np.clip(gauge, -1.0, 1.0))

    def detect_divergence(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
        window: int = 5,
    ) -> pd.DataFrame:
        """감성 vs 가격 방향 다이버전스 감지.

        Returns
        -------
        DataFrame : date, sent_direction, price_direction, divergence(bool)
        """
        if sentiment_df.empty or price_df.empty:
            return pd.DataFrame(columns=["date", "sent_direction", "price_direction", "divergence"])

        # 일별 감성 방향
        df_s = sentiment_df.copy()
        if not pd.api.types.is_datetime64_any_dtype(df_s["date"]):
            df_s["date"] = pd.to_datetime(df_s["date"], errors="coerce")
        daily_sent = df_s.groupby(df_s["date"].dt.date)["sentiment_score"].mean()
        sent_dir = np.sign(daily_sent.rolling(window, min_periods=1).mean().diff())

        # 가격 방향
        price_s = price_df["Close"] if "Close" in price_df.columns else price_df.iloc[:, 0]
        price_dir = np.sign(price_s.rolling(window, min_periods=1).mean().diff())

        # 인덱스 정렬
        common = sent_dir.index.intersection(price_dir.index)
        if len(common) == 0:
            return pd.DataFrame(columns=["date", "sent_direction", "price_direction", "divergence"])

        result = pd.DataFrame({
            "date": common,
            "sent_direction": sent_dir.loc[common].values,
            "price_direction": price_dir.loc[common].values,
        })
        result["divergence"] = result["sent_direction"] != result["price_direction"]
        return result

    @staticmethod
    def _compute_momentum(window_df: pd.DataFrame) -> float:
        """윈도우 내 일별 감성 변화율 평균."""
        if len(window_df) < 2:
            return 0.0
        daily_mean = window_df.groupby(window_df["date"].dt.date)["sentiment_score"].mean()
        if len(daily_mean) < 2:
            return 0.0
        return float(daily_mean.diff().mean())

    @staticmethod
    def _empty_stats() -> dict:
        return {
            "avg": 0.0,
            "article_count": 0,
            "positive_ratio": 0.0,
            "momentum": 0.0,
            "volatility": 0.0,
        }
