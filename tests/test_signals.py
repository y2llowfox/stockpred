"""Tests for prediction signals and filtering logic."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config.settings import (
    SIGNAL_BUY_THRESHOLD,
    SIGNAL_SELL_THRESHOLD,
    SIGNAL_COOLDOWN_DAYS,
    SIGNAL_VOLUME_MULTIPLIER,
)


# ── Helper functions (mirror run_prediction.py logic) ────────────────


def compute_ml_score(predicted_prices: np.ndarray, current_price: float) -> float:
    """Compute ML-based score in [-1, 1] from predicted price trajectory."""
    avg_predicted = float(np.mean(predicted_prices))
    pct_change = (avg_predicted - current_price) / current_price
    return float(np.clip(pct_change * 10, -1.0, 1.0))


def generate_signal(ml_score: float) -> str:
    """Convert score to BUY/SELL/HOLD signal."""
    if ml_score >= SIGNAL_BUY_THRESHOLD:
        return "BUY"
    elif ml_score <= SIGNAL_SELL_THRESHOLD:
        return "SELL"
    else:
        return "HOLD"


def apply_cooldown(signals: list[str], cooldown_days: int) -> list[str]:
    """After a BUY or SELL signal, force HOLD for cooldown_days days.

    Parameters
    ----------
    signals : list of str
        Raw signal sequence ("BUY", "SELL", "HOLD").
    cooldown_days : int
        Number of days to suppress signals after a trade.

    Returns
    -------
    list of str
        Filtered signals with cooldown applied.
    """
    result = []
    remaining_cooldown = 0
    for sig in signals:
        if remaining_cooldown > 0:
            result.append("HOLD")
            remaining_cooldown -= 1
        else:
            result.append(sig)
            if sig in ("BUY", "SELL"):
                remaining_cooldown = cooldown_days
    return result


def volume_filter(signal: str, current_volume: float, avg_volume: float) -> str:
    """Gate a signal: only allow BUY/SELL if volume exceeds threshold.

    Parameters
    ----------
    signal : str
        Raw signal.
    current_volume : float
        Today's volume.
    avg_volume : float
        Moving average volume.

    Returns
    -------
    str
        Signal (unchanged) if volume gate is met, otherwise "HOLD".
    """
    if signal in ("BUY", "SELL"):
        if current_volume < avg_volume * SIGNAL_VOLUME_MULTIPLIER:
            return "HOLD"
    return signal


# ── Tests ────────────────────────────────────────────────────────────


class TestMLScore:
    def test_ml_score_range(self):
        """compute_ml_score should always return a value in [-1, 1]."""
        current = 70000.0

        # Strong upward prediction
        preds_up = np.array([80000, 85000, 90000, 95000, 100000], dtype=float)
        score_up = compute_ml_score(preds_up, current)
        assert -1.0 <= score_up <= 1.0

        # Strong downward prediction
        preds_down = np.array([50000, 45000, 40000, 35000, 30000], dtype=float)
        score_down = compute_ml_score(preds_down, current)
        assert -1.0 <= score_down <= 1.0

        # Flat prediction
        preds_flat = np.array([70000, 70000, 70000, 70000, 70000], dtype=float)
        score_flat = compute_ml_score(preds_flat, current)
        assert -1.0 <= score_flat <= 1.0
        assert abs(score_flat) < 0.01


class TestSignalGeneration:
    def test_signal_buy(self):
        """Score above buy threshold should yield BUY."""
        score = SIGNAL_BUY_THRESHOLD + 0.1
        assert generate_signal(score) == "BUY"

    def test_signal_sell(self):
        """Score below sell threshold should yield SELL."""
        score = SIGNAL_SELL_THRESHOLD - 0.1
        assert generate_signal(score) == "SELL"

    def test_signal_hold(self):
        """Score between thresholds should yield HOLD."""
        score = 0.0
        assert generate_signal(score) == "HOLD"


class TestCooldownFilter:
    def test_cooldown_filter(self):
        """After a BUY/SELL, the next cooldown_days should be forced to HOLD."""
        signals = ["BUY", "BUY", "BUY", "BUY", "SELL", "SELL", "BUY"]
        filtered = apply_cooldown(signals, SIGNAL_COOLDOWN_DAYS)

        # First signal passes through
        assert filtered[0] == "BUY"

        # Next SIGNAL_COOLDOWN_DAYS entries must be HOLD
        for i in range(1, min(1 + SIGNAL_COOLDOWN_DAYS, len(filtered))):
            assert filtered[i] == "HOLD", (
                f"Expected HOLD at index {i} during cooldown, got {filtered[i]}"
            )

        # Verify the total number of non-HOLD signals is less than original
        original_trades = sum(1 for s in signals if s != "HOLD")
        filtered_trades = sum(1 for s in filtered if s != "HOLD")
        assert filtered_trades <= original_trades


class TestVolumeFilter:
    def test_volume_filter_passes(self):
        """BUY signal should pass when volume exceeds threshold."""
        avg_vol = 1_000_000
        high_vol = avg_vol * SIGNAL_VOLUME_MULTIPLIER + 1
        assert volume_filter("BUY", high_vol, avg_vol) == "BUY"

    def test_volume_filter_blocks(self):
        """BUY signal should be blocked when volume is too low."""
        avg_vol = 1_000_000
        low_vol = avg_vol * SIGNAL_VOLUME_MULTIPLIER - 1
        assert volume_filter("BUY", low_vol, avg_vol) == "HOLD"

    def test_volume_filter_hold_unchanged(self):
        """HOLD signal should pass through regardless of volume."""
        assert volume_filter("HOLD", 0, 1_000_000) == "HOLD"
