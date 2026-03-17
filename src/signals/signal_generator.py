"""복합 매매 신호 생성기 — ML·기술적·감성 점수를 가중 합산하여 BUY/SELL/HOLD 판단."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    SIGNAL_WEIGHTS,
    SIGNAL_BUY_THRESHOLD,
    SIGNAL_SELL_THRESHOLD,
    SIGNAL_CONSECUTIVE_DAYS,
    SIGNAL_VOLUME_MULTIPLIER,
    SIGNAL_COOLDOWN_DAYS,
    VOLUME_MA_PERIOD,
)


class SignalGenerator:
    """ML 예측, 기술적 지표, 감성 점수를 결합해 매매 신호를 생성한다."""

    def __init__(self):
        self.weights = SIGNAL_WEIGHTS
        self.buy_threshold = SIGNAL_BUY_THRESHOLD
        self.sell_threshold = SIGNAL_SELL_THRESHOLD
        self.consecutive_days = SIGNAL_CONSECUTIVE_DAYS
        self.volume_multiplier = SIGNAL_VOLUME_MULTIPLIER
        self.cooldown_days = SIGNAL_COOLDOWN_DAYS
        self.volume_ma_period = VOLUME_MA_PERIOD

    # ── 개별 점수 계산 ────────────────────────────────────────

    @staticmethod
    def _ml_score(direction_prob: float) -> float:
        """ML 상승 확률(0~1)을 -1 ~ +1 스케일로 변환한다."""
        return float(direction_prob) * 2 - 1

    @staticmethod
    def _technical_score(row: pd.Series) -> float:
        """기술적 지표 기반 점수를 -1 ~ +1 범위로 반환한다.

        사용 지표:
        - RSI: 과매도(<30) → +1, 과매수(>70) → -1, 그 외 선형 보간
        - MACD: 양수 → +1, 음수 → -1
        - 골든/데드 크로스: sma5 > sma20 → +1, sma5 < sma20 → -1
        - 볼린저 밴드 위치: 하단 근처 → +1, 상단 근처 → -1
        """
        signals = []

        # RSI
        rsi = row.get("rsi")
        if rsi is not None and not np.isnan(rsi):
            if rsi < 30:
                signals.append(1.0)
            elif rsi > 70:
                signals.append(-1.0)
            else:
                # 선형 보간: 30 → +1, 50 → 0, 70 → -1
                signals.append(1.0 - (rsi - 30) / 20.0)

        # MACD
        macd = row.get("macd")
        if macd is not None and not np.isnan(macd):
            signals.append(1.0 if macd > 0 else -1.0)

        # 골든/데드 크로스 (sma5 vs sma20)
        sma5 = row.get("sma5")
        sma20 = row.get("sma20")
        if (
            sma5 is not None
            and sma20 is not None
            and not np.isnan(sma5)
            and not np.isnan(sma20)
        ):
            if sma5 > sma20:
                signals.append(1.0)
            elif sma5 < sma20:
                signals.append(-1.0)
            else:
                signals.append(0.0)

        # 볼린저 밴드 위치
        bb_upper = row.get("bb_upper")
        bb_lower = row.get("bb_lower")
        close = row.get("close")
        if (
            bb_upper is not None
            and bb_lower is not None
            and close is not None
            and not np.isnan(bb_upper)
            and not np.isnan(bb_lower)
            and not np.isnan(close)
            and bb_upper != bb_lower
        ):
            # 정규화: 하단=+1, 상단=-1
            bb_pos = (close - bb_lower) / (bb_upper - bb_lower)
            signals.append(1.0 - 2.0 * bb_pos)

        if not signals:
            return 0.0
        return float(np.clip(np.mean(signals), -1.0, 1.0))

    @staticmethod
    def _sentiment_score(sentiment: float) -> float:
        """일별 평균 감성 점수(-1 ~ +1)를 그대로 반환한다."""
        if sentiment is None or np.isnan(sentiment):
            return 0.0
        return float(np.clip(sentiment, -1.0, 1.0))

    # ── 단일 행 신호 ─────────────────────────────────────────

    def generate_signal(
        self,
        df_row: pd.Series,
        direction_prob: float,
        sentiment: float,
    ) -> dict:
        """단일 시점의 복합 매매 신호를 생성한다.

        Returns:
            dict with keys: date, composite_score, signal, ml_score,
            tech_score, sent_score
        """
        ml = self._ml_score(direction_prob)
        tech = self._technical_score(df_row)
        sent = self._sentiment_score(sentiment)

        composite = (
            self.weights["ml"] * ml
            + self.weights["technical"] * tech
            + self.weights["sentiment"] * sent
        )

        if composite >= self.buy_threshold:
            signal = "BUY"
        elif composite <= self.sell_threshold:
            signal = "SELL"
        else:
            signal = "HOLD"

        date = df_row.get("date", df_row.name)

        return {
            "date": date,
            "composite_score": round(composite, 4),
            "signal": signal,
            "ml_score": round(ml, 4),
            "tech_score": round(tech, 4),
            "sent_score": round(sent, 4),
        }

    # ── 전체 시계열 신호 ──────────────────────────────────────

    def generate_signals(
        self,
        df: pd.DataFrame,
        direction_probs: np.ndarray | list,
        sentiments: np.ndarray | list,
    ) -> pd.DataFrame:
        """전체 DataFrame에 대해 신호를 생성하고 필터를 적용한다.

        필터:
        1. 연속일 확인 — 동일 신호가 consecutive_days 연속이어야 확정
        2. 거래량 필터 — volume > 20일 이동평균 * volume_multiplier
        3. 쿨다운 — 신호 발생 후 cooldown_days 동안 추가 신호 억제

        Returns:
            pd.DataFrame with columns: date, composite_score, signal,
            ml_score, tech_score, sent_score
        """
        direction_probs = np.asarray(direction_probs)
        sentiments = np.asarray(sentiments)

        # 1) 행별 원시 신호 생성
        raw_signals = []
        for i, (idx, row) in enumerate(df.iterrows()):
            sig = self.generate_signal(row, direction_probs[i], sentiments[i])
            raw_signals.append(sig)

        signals_df = pd.DataFrame(raw_signals)

        # 2) 거래량 필터 — volume 열이 있을 때만 적용
        if "volume" in df.columns:
            vol = df["volume"].values
            vol_ma = (
                pd.Series(vol)
                .rolling(window=self.volume_ma_period, min_periods=1)
                .mean()
                .values
            )
            volume_ok = vol > vol_ma * self.volume_multiplier
        else:
            volume_ok = np.ones(len(df), dtype=bool)

        # 3) 연속일 확인 필터
        raw_signal_list = signals_df["signal"].tolist()
        confirmed = [False] * len(raw_signal_list)
        for i in range(len(raw_signal_list)):
            if raw_signal_list[i] == "HOLD":
                continue
            # 현재 신호가 consecutive_days 연속인지 확인
            count = 1
            for j in range(i - 1, -1, -1):
                if raw_signal_list[j] == raw_signal_list[i]:
                    count += 1
                else:
                    break
                if count >= self.consecutive_days:
                    break
            if count >= self.consecutive_days:
                confirmed[i] = True

        # 4) 쿨다운 필터 적용 + 최종 신호 결정
        final_signals = []
        last_signal_idx = -self.cooldown_days - 1  # 처음부터 신호 허용

        for i in range(len(signals_df)):
            if (
                confirmed[i]
                and volume_ok[i]
                and (i - last_signal_idx) > self.cooldown_days
            ):
                final_signals.append(raw_signal_list[i])
                last_signal_idx = i
            else:
                final_signals.append("HOLD")

        signals_df["signal"] = final_signals
        return signals_df
