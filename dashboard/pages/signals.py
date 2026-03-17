"""Signals 페이지 — 현재 신호, 신호 히스토리, 스코어 분해, 시뮬레이션 수익."""

from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import TICKERS, PROCESSED_DIR
from dashboard.components.charts import signal_chart


# ── 캐시 데이터 로더 ────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_signals(ticker_code: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / f"{ticker_code}_signals.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


@st.cache_data(ttl=300)
def _load_prices(ticker_code: str) -> Optional[pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_features.csv",
        PROCESSED_DIR / f"{ticker_code}.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


def _compute_simulated_return(signals_df: pd.DataFrame, prices_df: pd.DataFrame) -> Optional[float]:
    """매매 신호 기반 시뮬레이션 수익률을 계산."""
    try:
        sig_col = "Signal" if "Signal" in signals_df.columns else "signal"
        if sig_col not in signals_df.columns or "Close" not in prices_df.columns:
            return None

        merged = prices_df[["Close"]].copy()
        merged["signal"] = signals_df[sig_col].reindex(merged.index).fillna("HOLD")
        merged["daily_return"] = merged["Close"].pct_change()

        position = 0  # 0: 현금, 1: 보유
        strategy_returns = []
        for _, row in merged.iterrows():
            if row["signal"] == "BUY":
                position = 1
            elif row["signal"] == "SELL":
                position = 0
            strategy_returns.append(row["daily_return"] * position if pd.notna(row["daily_return"]) else 0)

        cumulative = 1.0
        for r in strategy_returns:
            cumulative *= (1 + r)
        return (cumulative - 1) * 100
    except Exception:
        return None


# ── 렌더 ────────────────────────────────────────────────────

def render() -> None:
    """Signals 페이지를 렌더링한다."""
    ticker_name = st.session_state.get("selected_ticker_name", list(TICKERS.keys())[0])
    ticker_code = st.session_state.get("selected_ticker_code", TICKERS[ticker_name])

    st.header(f"Signals -- {ticker_name} ({ticker_code})")

    signals_df = _load_signals(ticker_code)
    prices_df = _load_prices(ticker_code)

    if signals_df is None or signals_df.empty:
        st.warning(
            "매매 신호 데이터가 없습니다. 파이프라인을 먼저 실행하세요.\n\n"
            "```bash\n"
            "python -m src.signals\n"
            "```"
        )
        return

    sig_col = "Signal" if "Signal" in signals_df.columns else "signal"

    # ── 1) 현재 신호 배지 (BUY / SELL / HOLD) ─────────────
    st.subheader("현재 매매 신호")
    latest = signals_df.iloc[-1]
    current_signal = latest.get(sig_col, "HOLD") if hasattr(latest, "get") else str(latest[sig_col]) if sig_col in latest.index else "HOLD"

    badge_styles = {
        "BUY": ("background:#e74c3c; color:white;", "매수 (BUY)"),
        "SELL": ("background:#3498db; color:white;", "매도 (SELL)"),
        "HOLD": ("background:#95a5a6; color:white;", "관망 (HOLD)"),
    }
    style, label = badge_styles.get(current_signal, badge_styles["HOLD"])
    st.markdown(
        f"<div style='text-align:center; padding:30px;'>"
        f"<span style='font-size:3rem; font-weight:bold; padding:15px 40px; "
        f"border-radius:15px; {style}'>{label}</span></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── 2) 신호 스코어 분해 ────────────────────────────────
    st.subheader("신호 스코어 분해")
    score_cols_map = {
        "ML 스코어": ["ml_score", "ml"],
        "기술적 스코어": ["tech_score", "technical_score", "tech"],
        "감성 스코어": ["sent_score", "sentiment_score", "sent"],
        "종합 스코어": ["composite_score", "composite", "total_score"],
    }

    score_metrics = st.columns(4)
    for i, (display_name, possible_cols) in enumerate(score_cols_map.items()):
        value = None
        for col in possible_cols:
            if col in latest.index:
                value = latest[col]
                break
        with score_metrics[i]:
            if value is not None:
                delta_color = "normal"
                st.metric(display_name, f"{float(value):+.3f}")
            else:
                st.metric(display_name, "N/A")

    st.markdown("---")

    # ── 3) 신호 히스토리 차트 ──────────────────────────────
    st.subheader("신호 히스토리 차트")
    if prices_df is not None and "Close" in prices_df.columns:
        # signal_chart 에 맞게 데이터 준비
        chart_signals = signals_df.copy()
        chart_signals = chart_signals.reset_index()
        if "Date" not in chart_signals.columns:
            chart_signals.columns = ["Date"] + list(chart_signals.columns[1:])

        # Signal / Price 컬럼 통일
        if sig_col != "Signal":
            chart_signals = chart_signals.rename(columns={sig_col: "Signal"})

        if "Price" not in chart_signals.columns and "price" in chart_signals.columns:
            chart_signals = chart_signals.rename(columns={"price": "Price"})
        elif "Price" not in chart_signals.columns:
            # prices_df에서 Close 매핑
            price_map = prices_df["Close"].to_dict()
            chart_signals["Price"] = chart_signals["Date"].map(
                lambda d: price_map.get(d, None)
            )

        # 가격 데이터 준비
        prices_chart = prices_df.tail(120).copy()
        prices_chart = prices_chart.reset_index()
        if "Date" not in prices_chart.columns:
            prices_chart.columns = ["Date"] + list(prices_chart.columns[1:])

        # BUY/SELL만 필터
        active_chart = chart_signals[chart_signals["Signal"].isin(["BUY", "SELL"])]
        if "Date" in prices_chart.columns and not active_chart.empty:
            min_date = prices_chart["Date"].min()
            active_chart = active_chart[active_chart["Date"] >= min_date]

        fig = signal_chart(prices_chart, active_chart)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("가격 데이터가 없어 차트를 표시할 수 없습니다.")

    st.markdown("---")

    # ── 4) 시뮬레이션 수익 ─────────────────────────────────
    st.subheader("신호 기반 시뮬레이션 수익")
    if prices_df is not None:
        sim_return = _compute_simulated_return(signals_df, prices_df)
        if sim_return is not None:
            buy_hold_return = 0.0
            if "Close" in prices_df.columns and len(prices_df) > 1:
                buy_hold_return = (
                    prices_df["Close"].iloc[-1] / prices_df["Close"].iloc[0] - 1
                ) * 100

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("전략 수익률", f"{sim_return:+.2f}%")
            with col2:
                st.metric("바이앤홀드", f"{buy_hold_return:+.2f}%")
            with col3:
                excess = sim_return - buy_hold_return
                st.metric("초과 수익", f"{excess:+.2f}%", delta=f"{excess:+.2f}%")
        else:
            st.info("시뮬레이션 수익을 계산할 수 없습니다.")
    else:
        st.info("가격 데이터가 없어 시뮬레이션을 실행할 수 없습니다.")

    st.markdown("---")

    # ── 5) 신호 이력 테이블 ────────────────────────────────
    st.subheader("신호 이력 (BUY/SELL만)")
    active_signals = signals_df[signals_df[sig_col].isin(["BUY", "SELL"])].tail(30)
    if not active_signals.empty:
        st.dataframe(
            active_signals.sort_index(ascending=False),
            use_container_width=True,
            height=400,
        )
    else:
        st.info("기간 내 BUY/SELL 신호가 없습니다.")
