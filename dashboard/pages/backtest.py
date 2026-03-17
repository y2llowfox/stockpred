"""Backtest 페이지 — 수익 곡선, 성과 통계, 트레이드 로그."""

from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import TICKERS, PROCESSED_DIR
from dashboard.components.charts import equity_curve_chart


# ── 캐시 데이터 로더 ────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_backtest(ticker_code: str) -> Optional[pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_backtest.csv",
        PROCESSED_DIR / f"{ticker_code}_bt.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


@st.cache_data(ttl=300)
def _load_backtest_stats(ticker_code: str) -> Optional[pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_backtest_stats.csv",
        PROCESSED_DIR / f"{ticker_code}_bt_stats.csv",
    ]
    for path in candidates:
        if path.exists():
            return pd.read_csv(path, index_col=0)
    return None


def _compute_stats(bt: pd.DataFrame) -> dict:
    """백테스트 DataFrame에서 핵심 성과 지표를 계산."""
    stats = {}

    strat_col = None
    bench_col = None
    for c in ["strategy_equity", "strategy", "equity"]:
        if c in bt.columns:
            strat_col = c
            break
    for c in ["benchmark_equity", "benchmark", "buy_hold"]:
        if c in bt.columns:
            bench_col = c
            break

    if strat_col and len(bt) > 1:
        strat = bt[strat_col]
        total_return = (strat.iloc[-1] / strat.iloc[0] - 1) * 100
        stats["전략 총수익률 (%)"] = round(total_return, 2)

        # 일간 수익률
        daily_ret = strat.pct_change().dropna()
        if len(daily_ret) > 0 and daily_ret.std() > 0:
            sharpe = (daily_ret.mean() / daily_ret.std()) * (252 ** 0.5)
            stats["Sharpe Ratio"] = round(sharpe, 2)
        else:
            stats["Sharpe Ratio"] = 0.0

        # 최대 낙폭
        cummax = strat.cummax()
        drawdown = (strat - cummax) / cummax
        max_dd = drawdown.min() * 100
        stats["최대 낙폭 (%)"] = round(max_dd, 2)

    if bench_col and len(bt) > 1:
        bench = bt[bench_col]
        bench_return = (bench.iloc[-1] / bench.iloc[0] - 1) * 100
        stats["바이앤홀드 수익률 (%)"] = round(bench_return, 2)

    # 승률 (트레이드 기반)
    trade_col = None
    for c in ["trade_signal", "signal", "trade"]:
        if c in bt.columns:
            trade_col = c
            break

    if trade_col and "Close" in bt.columns:
        trades = bt[bt[trade_col].isin(["BUY", "SELL"])].copy()
        if len(trades) >= 2:
            # 간단한 승률 계산: BUY->SELL 쌍
            wins = 0
            total_trades = 0
            buy_price = None
            for _, row in trades.iterrows():
                if row[trade_col] == "BUY":
                    buy_price = row["Close"]
                elif row[trade_col] == "SELL" and buy_price is not None:
                    total_trades += 1
                    if row["Close"] > buy_price:
                        wins += 1
                    buy_price = None
            if total_trades > 0:
                stats["승률 (%)"] = round(wins / total_trades * 100, 1)
                stats["총 거래 횟수"] = total_trades

    return stats


# ── 렌더 ────────────────────────────────────────────────────

def render() -> None:
    """Backtest 페이지를 렌더링한다."""
    ticker_name = st.session_state.get("selected_ticker_name", list(TICKERS.keys())[0])
    ticker_code = st.session_state.get("selected_ticker_code", TICKERS[ticker_name])

    st.header(f"Backtest -- {ticker_name} ({ticker_code})")

    bt = _load_backtest(ticker_code)
    if bt is None:
        st.warning(
            "백테스트 결과가 없습니다. 모델 학습 및 백테스트를 먼저 실행하세요.\n\n"
            "```bash\n"
            "python -m src.models.lstm_model\n"
            "python -m src.models.xgboost_model\n"
            "python -m src.models.ensemble\n"
            "```"
        )
        return

    # ── 1) 수익 곡선 (전략 vs 바이앤홀드) ──────────────────
    st.subheader("수익 곡선 비교")

    strat_col = None
    bench_col = None
    for c in ["strategy_equity", "strategy", "equity"]:
        if c in bt.columns:
            strat_col = c
            break
    for c in ["benchmark_equity", "benchmark", "buy_hold"]:
        if c in bt.columns:
            bench_col = c
            break

    if strat_col and bench_col:
        equity_df = pd.DataFrame({"Value": bt[strat_col]}, index=bt.index)
        bench_df = pd.DataFrame({"Value": bt[bench_col]}, index=bt.index)
        fig = equity_curve_chart(equity_df, bench_df)
        st.plotly_chart(fig, use_container_width=True)
    elif strat_col:
        st.line_chart(bt[strat_col])
        st.info("벤치마크(바이앤홀드) 데이터가 없어 전략 수익만 표시합니다.")
    else:
        st.warning(
            "수익 곡선 데이터 컬럼을 찾을 수 없습니다. "
            "strategy_equity / benchmark_equity 컬럼이 필요합니다."
        )

    st.markdown("---")

    # ── 2) 성과 통계 테이블 ────────────────────────────────
    st.subheader("성과 통계")

    # 외부 통계 파일 우선 확인
    ext_stats = _load_backtest_stats(ticker_code)
    if ext_stats is not None:
        st.dataframe(ext_stats, use_container_width=True)
    else:
        # 자체 계산
        computed_stats = _compute_stats(bt)
        if computed_stats:
            stat_cols = st.columns(len(computed_stats))
            for i, (key, val) in enumerate(computed_stats.items()):
                with stat_cols[i] if i < len(stat_cols) else st.columns(1)[0]:
                    st.metric(key, f"{val}")

            # 표 형태로도 제공
            stats_df = pd.DataFrame(
                list(computed_stats.items()),
                columns=["지표", "값"],
            )
            st.dataframe(stats_df.set_index("지표"), use_container_width=True)
        else:
            st.info("성과 통계를 계산할 수 없습니다.")

    st.markdown("---")

    # ── 3) 트레이드 로그 ───────────────────────────────────
    st.subheader("트레이드 로그")

    trade_col = None
    for c in ["trade_signal", "signal", "trade"]:
        if c in bt.columns:
            trade_col = c
            break

    if trade_col:
        trades = bt[bt[trade_col].isin(["BUY", "SELL"])].copy()
        if not trades.empty:
            # 표시할 컬럼 선택
            display_cols = [trade_col]
            for c in ["Close", "price", "volume", "return", "pnl", "cumulative_pnl"]:
                if c in trades.columns:
                    display_cols.append(c)
            st.dataframe(
                trades[display_cols].sort_index(ascending=False).head(100),
                use_container_width=True,
                height=400,
            )

            # 다운로드 버튼
            csv_data = trades.to_csv()
            st.download_button(
                label="트레이드 로그 CSV 다운로드",
                data=csv_data,
                file_name=f"{ticker_code}_trade_log.csv",
                mime="text/csv",
            )
        else:
            st.info("기간 내 발생한 매매 신호(BUY/SELL)가 없습니다.")
    else:
        st.info(
            "트레이드 신호 컬럼을 찾을 수 없습니다. "
            "trade_signal 컬럼이 백테스트 결과에 포함되어야 합니다."
        )
