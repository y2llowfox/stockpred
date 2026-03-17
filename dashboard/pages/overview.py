"""Overview 페이지 — KPI 카드 + 캔들스틱 + 예측 오버레이 + 최신 신호 + 감성 게이지."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from config.settings import PROCESSED_DIR, MODEL_DIR, TICKERS
from dashboard.components.charts import candlestick_chart, prediction_overlay_chart
from dashboard.components.metrics_cards import render_kpi_cards
from src.data_collection.realtime_quote import fetch_realtime_quote


# ── 유틸 ────────────────────────────────────────────────────

def _date_col(path: Path) -> bool:
    """CSV 첫 행에 Date 컬럼이 있는지 빠르게 확인."""
    try:
        cols = pd.read_csv(path, nrows=0).columns
        return "Date" in cols
    except Exception:
        return False


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """인덱스에 Date가 있으면 컬럼으로 리셋."""
    if "Date" not in df.columns and df.index.name == "Date":
        df = df.reset_index()
    return df


# ── 캐시 데이터 로더 ────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_price_data(ticker_code: str) -> Optional[pd.DataFrame]:
    """processed 디렉토리에서 가격 데이터를 로드한다."""
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_features.csv",
        PROCESSED_DIR / f"{ticker_code}.csv",
        PROCESSED_DIR / f"{ticker_code}_processed.csv",
    ]
    for path in candidates:
        if path.exists():
            has_date = _date_col(path)
            df = pd.read_csv(
                path,
                parse_dates=["Date"] if has_date else True,
                index_col=0 if not has_date else None,
            )
            return _normalize_df(df)
    return None


@st.cache_data(ttl=300)
def _load_predictions(ticker_code: str) -> Optional[pd.DataFrame]:
    candidates = [
        PROCESSED_DIR / f"{ticker_code}_predictions.csv",
        MODEL_DIR / f"{ticker_code}_predictions.csv",
    ]
    for path in candidates:
        if path.exists():
            has_date = _date_col(path)
            df = pd.read_csv(
                path,
                parse_dates=["Date"] if has_date else True,
                index_col=0 if not has_date else None,
            )
            df = _normalize_df(df)
            if "predicted" in df.columns and "Predicted" not in df.columns:
                df = df.rename(columns={"predicted": "Predicted"})
            return df
    return None


@st.cache_data(ttl=300)
def _load_signals(ticker_code: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / f"{ticker_code}_signals.csv"
    if path.exists():
        has_date = _date_col(path)
        df = pd.read_csv(
            path,
            parse_dates=["Date"] if has_date else True,
            index_col=0 if not has_date else None,
        )
        return _normalize_df(df)
    return None


@st.cache_data(ttl=300)
def _load_sentiment(ticker_code: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / f"{ticker_code}_sentiment.csv"
    if path.exists():
        has_date = _date_col(path)
        df = pd.read_csv(
            path,
            parse_dates=["Date"] if has_date else True,
            index_col=0 if not has_date else None,
        )
        return _normalize_df(df)
    return None


@st.cache_data(ttl=300)
def _load_model_metrics(ticker_code: str) -> Optional[dict]:
    candidates = [
        MODEL_DIR / f"{ticker_code}_metrics.json",
        MODEL_DIR / f"{ticker_code}_ensemble_metrics.json",
    ]
    for path in candidates:
        if path.exists():
            with open(path) as f:
                return json.load(f)
    return None


# ── 렌더 ────────────────────────────────────────────────────

def render() -> None:
    """Overview 페이지를 렌더링한다."""
    ticker_name = st.session_state.get("selected_ticker_name", list(TICKERS.keys())[0])
    ticker_code = st.session_state.get("selected_ticker_code", TICKERS[ticker_name])

    st.header(f"Overview -- {ticker_name} ({ticker_code})")

    # ── 데이터 로드 ────────────────────────────────────────
    df = _load_price_data(ticker_code)
    predictions = _load_predictions(ticker_code)
    signals_df = _load_signals(ticker_code)
    sentiment_df = _load_sentiment(ticker_code)
    model_metrics = _load_model_metrics(ticker_code)

    if df is None:
        st.warning(
            "가격 데이터를 찾을 수 없습니다. "
            "먼저 데이터 수집 파이프라인을 실행하세요:\n\n"
            "```bash\n"
            "python -m src.data_collection.stock_data\n"
            "python -m src.preprocessing.data_cleaner\n"
            "python -m src.preprocessing.feature_engineer\n"
            "```"
        )
        return

    # 최근 6개월 필터링
    if "Date" in df.columns:
        six_months_ago = datetime.now() - timedelta(days=180)
        df_display = df[df["Date"] >= six_months_ago].copy()
        if df_display.empty:
            df_display = df.tail(120).copy()
    else:
        df_display = df.tail(120).copy()

    # ── 실시간 시세 ─────────────────────────────────────────
    try:
        quote = fetch_realtime_quote(ticker_code)
        rt_price = quote["price"]
        rt_change = quote["change"]
        rt_pct = quote["change_pct"]
        st.info(
            f"실시간 시세: **{rt_price:,}원** "
            f"(전일대비 {rt_change:+,}원, {rt_pct:+.2f}%) | "
            f"시가 {quote['open']:,} / 고가 {quote['high']:,} / "
            f"저가 {quote['low']:,} / 거래량 {quote['volume']:,}"
        )
    except Exception:
        rt_price = None

    # ── KPI 카드 ───────────────────────────────────────────
    current_price = rt_price if rt_price else (float(df["Close"].iloc[-1]) if "Close" in df.columns else None)
    predicted_price = None
    change_pct = None

    if predictions is not None and "Predicted" in predictions.columns and not predictions.empty:
        predicted_price = float(predictions["Predicted"].dropna().iloc[-1])
        if current_price and predicted_price:
            change_pct = (predicted_price - current_price) / current_price * 100

    signal = "N/A"
    if signals_df is not None and not signals_df.empty:
        sig_col = "Signal" if "Signal" in signals_df.columns else "signal"
        if sig_col in signals_df.columns:
            signal = str(signals_df[sig_col].iloc[-1])

    sentiment_score = None
    if sentiment_df is not None and not sentiment_df.empty:
        sent_col = "Score" if "Score" in sentiment_df.columns else "avg_sentiment"
        if sent_col in sentiment_df.columns:
            sentiment_score = float(sentiment_df[sent_col].iloc[-1])

    accuracy = None
    if model_metrics:
        accuracy = model_metrics.get("direction_accuracy", model_metrics.get("accuracy"))

    render_kpi_cards({
        "current_price": current_price,
        "predicted_price": predicted_price,
        "change_pct": change_pct,
        "signal": signal,
        "model_accuracy": accuracy,
        "sentiment_score": sentiment_score,
    })

    st.markdown("---")

    # ── 메인 차트 ──────────────────────────────────────────
    if predictions is not None and "Predicted" in predictions.columns:
        if "Date" in predictions.columns and "Date" in df_display.columns:
            min_date = df_display["Date"].min()
            preds_display = predictions[predictions["Date"] >= min_date].copy()
        else:
            preds_display = predictions.tail(len(df_display)).copy()
        fig = prediction_overlay_chart(df_display, preds_display, title=f"{ticker_name} 주가 + 예측")
    else:
        fig = candlestick_chart(df_display, title=f"{ticker_name} 주가 차트")
        if predictions is None:
            st.info(
                "예측 데이터가 없습니다. 모델 학습 후 예측 파이프라인을 실행하세요.\n\n"
                "```bash\npython -m src.models.ensemble\n```"
            )

    st.plotly_chart(fig, use_container_width=True)

    # ── 하단: 최신 신호 + 감성 게이지 ──────────────────────
    col_signal, col_sentiment = st.columns(2)

    with col_signal:
        st.subheader("최신 매매 신호")
        if signals_df is not None and not signals_df.empty:
            sig_val = signal
            badge_colors = {"BUY": "#e74c3c", "SELL": "#3498db", "HOLD": "#95a5a6"}
            badge_color = badge_colors.get(sig_val, "#95a5a6")
            st.markdown(
                f"<div style='text-align:center; padding:20px;'>"
                f"<span style='font-size:2.5rem; font-weight:bold; color:{badge_color};'>"
                f"{sig_val}</span></div>",
                unsafe_allow_html=True,
            )
            if "Date" in signals_df.columns:
                st.caption(f"기준일: {signals_df['Date'].iloc[-1]}")
            st.dataframe(
                signals_df.tail(10).sort_index(ascending=False),
                use_container_width=True,
                height=200,
            )
        else:
            st.warning(
                "신호 데이터가 없습니다. 신호 생성 파이프라인을 실행하세요.\n\n"
                "```bash\npython -m src.signals\n```"
            )

    with col_sentiment:
        st.subheader("감성 게이지")
        if sentiment_score is not None:
            gauge_val = (sentiment_score + 1) / 2 * 100
            st.progress(min(max(int(gauge_val), 0), 100))
            label = "긍정" if sentiment_score > 0.1 else ("부정" if sentiment_score < -0.1 else "중립")
            st.markdown(
                f"<div style='text-align:center;'>"
                f"<span style='font-size:1.5rem;'>{sentiment_score:+.3f} ({label})</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            if sentiment_df is not None and len(sentiment_df) > 1:
                sent_col = "Score" if "Score" in sentiment_df.columns else "avg_sentiment"
                if sent_col in sentiment_df.columns:
                    recent_sent = sentiment_df.tail(30)
                    chart_data = recent_sent[[sent_col]].copy()
                    chart_data.columns = ["감성 점수"]
                    st.line_chart(chart_data, height=200)
        else:
            st.warning(
                "감성 분석 데이터가 없습니다. 감성 분석 파이프라인을 실행하세요.\n\n"
                "```bash\npython -m src.sentiment.news_sentiment\n```"
            )
