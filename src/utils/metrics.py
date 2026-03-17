"""평가 지표 및 백테스트 유틸리티."""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import SIGNAL_BUY_THRESHOLD, SIGNAL_SELL_THRESHOLD


# ── 기본 회귀 지표 ────────────────────────────────────────────


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error (0~100 스케일이 아닌 비율 값)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """방향 예측 정확도 — 전일 대비 등락 방향 일치 비율.

    첫 번째 값은 비교 대상이 없으므로 제외한다.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return float("nan")
    true_dir = np.sign(np.diff(y_true))
    pred_dir = np.sign(np.diff(y_pred))
    return float(np.mean(true_dir == pred_dir))


# ── 포트폴리오 지표 ──────────────────────────────────────────


def sharpe_ratio(
    returns: np.ndarray,
    risk_free: float = 0.035,
) -> float:
    """연율화 샤프 비율 (일별 수익률 기준, 거래일 252일 가정)."""
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2 or np.std(returns, ddof=1) == 0:
        return 0.0
    daily_rf = (1 + risk_free) ** (1 / 252) - 1
    excess = returns - daily_rf
    return float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252))


def max_drawdown(equity_curve: np.ndarray) -> float:
    """최대 낙폭 (MDD) — 0 이하의 음수 비율로 반환한다."""
    equity_curve = np.asarray(equity_curve, dtype=float)
    if len(equity_curve) < 2:
        return 0.0
    peak = np.maximum.accumulate(equity_curve)
    drawdown = (equity_curve - peak) / np.where(peak == 0, 1, peak)
    return float(np.min(drawdown))


# ── 종합 지표 ────────────────────────────────────────────────


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """회귀 예측에 대한 모든 기본 지표를 한 번에 계산한다.

    Returns:
        dict with keys: rmse, mape, direction_accuracy
    """
    return {
        "rmse": rmse(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "direction_accuracy": direction_accuracy(y_true, y_pred),
    }


# ── 백테스트 ─────────────────────────────────────────────────


def backtest_strategy(
    signals_df: pd.DataFrame,
    prices: np.ndarray | pd.Series,
) -> dict:
    """단순 매매 시뮬레이션 — 매수/매도 신호에 따라 롱 포지션만 운용한다.

    Args:
        signals_df: generate_signals() 결과. 'signal' 열 필수.
        prices: 종가 시계열 (signals_df와 길이 동일).

    Returns:
        dict with keys: total_return, sharpe, max_drawdown, win_rate,
        num_trades, equity_curve
    """
    prices = np.asarray(prices, dtype=float)
    signals = signals_df["signal"].values

    equity = 1.0
    equity_curve = [equity]
    in_position = False
    entry_price = 0.0
    trade_returns = []

    for i in range(1, len(prices)):
        if in_position:
            # 포지션 보유 중 — 일별 수익 반영
            daily_ret = (prices[i] - prices[i - 1]) / prices[i - 1]
            equity *= 1 + daily_ret

        if signals[i] == "BUY" and not in_position:
            in_position = True
            entry_price = prices[i]
        elif signals[i] == "SELL" and in_position:
            trade_ret = (prices[i] - entry_price) / entry_price
            trade_returns.append(trade_ret)
            in_position = False

        equity_curve.append(equity)

    equity_curve = np.array(equity_curve)

    # 일별 수익률
    daily_returns = np.diff(equity_curve) / np.where(
        equity_curve[:-1] == 0, 1, equity_curve[:-1]
    )

    num_trades = len(trade_returns)
    win_rate = (
        float(np.mean(np.array(trade_returns) > 0)) if num_trades > 0 else 0.0
    )

    return {
        "total_return": float(equity_curve[-1] / equity_curve[0] - 1),
        "sharpe": sharpe_ratio(daily_returns),
        "max_drawdown": max_drawdown(equity_curve),
        "win_rate": win_rate,
        "num_trades": num_trades,
        "equity_curve": equity_curve,
    }
