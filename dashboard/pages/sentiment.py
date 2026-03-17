"""Sentiment 페이지 — 스피도미터 게이지, 멀티 타임프레임, 히트맵, 상관관계, 모멘텀, 뉴스 피드."""

import json
from typing import Optional, List

import pandas as pd
import streamlit as st

from config.settings import TICKERS, PROCESSED_DIR, CACHE_DIR, SENTIMENT_TIMEFRAMES
from dashboard.components.charts import (
    sentiment_timeline,
    sentiment_gauge_chart,
    sentiment_heatmap,
    sentiment_price_correlation,
    sentiment_confidence_indicator,
    sentiment_momentum_chart,
)


# ── 캐시 데이터 로더 ────────────────────────────────────────

@st.cache_data(ttl=300)
def _load_sentiment(ticker_code: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / f"{ticker_code}_sentiment.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"] if "date" in pd.read_csv(path, nrows=0).columns else True)
    return None


@st.cache_data(ttl=300)
def _load_sentiment_daily(ticker_code: str) -> Optional[pd.DataFrame]:
    path = PROCESSED_DIR / f"{ticker_code}_sentiment_daily.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df
    return None


@st.cache_data(ttl=300)
def _load_price(ticker_code: str) -> Optional[pd.DataFrame]:
    from config.settings import RAW_DIR
    path = RAW_DIR / f"{ticker_code}_ohlcv.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


@st.cache_data(ttl=300)
def _load_news(ticker_code: str) -> List[dict]:
    candidates = [
        CACHE_DIR / f"{ticker_code}_news.json",
        CACHE_DIR / f"{ticker_code}_articles.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                with open(path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, Exception):
                pass
    return []


# ── 렌더 ────────────────────────────────────────────────────

def render() -> None:
    """Sentiment 페이지를 렌더링한다."""
    ticker_name = st.session_state.get("selected_ticker_name", list(TICKERS.keys())[0])
    ticker_code = st.session_state.get("selected_ticker_code", TICKERS[ticker_name])

    st.header(f"Sentiment -- {ticker_name} ({ticker_code})")

    sentiment_df = _load_sentiment(ticker_code)
    sentiment_daily = _load_sentiment_daily(ticker_code)
    price_df = _load_price(ticker_code)

    if sentiment_df is None or sentiment_df.empty:
        st.warning(
            "감성 분석 데이터가 없습니다. 데이터 수집 및 감성 분석 파이프라인을 실행하세요.\n\n"
            "```bash\n"
            "python scripts/collect_data.py --ticker " + ticker_code + "\n"
            "```"
        )
        return

    # ── 컬럼 정규화 ───────────────────────────────────────
    sent_col = "final_score" if "final_score" in sentiment_df.columns else (
        "sentiment_score" if "sentiment_score" in sentiment_df.columns else "avg_sentiment"
    )
    date_col = "date" if "date" in sentiment_df.columns else sentiment_df.index.name

    # 게이지 복합 지수 계산
    from src.sentiment.sentiment_aggregator import SentimentAggregator
    aggregator = SentimentAggregator()
    multi_tf = aggregator.compute_multi_timeframe(sentiment_df)
    gauge_value = aggregator.compute_gauge(multi_tf)
    total_articles = sum(tf["article_count"] for tf in multi_tf.values())

    # ══════════════════════════════════════════════════════════
    # ROW 1: 스피도미터 게이지 + 신뢰도 신호등
    # ══════════════════════════════════════════════════════════
    row1_col1, row1_col2 = st.columns([2, 1])
    with row1_col1:
        fig_gauge = sentiment_gauge_chart(gauge_value, title="감성 복합 게이지")
        st.plotly_chart(fig_gauge, use_container_width=True)
    with row1_col2:
        fig_conf = sentiment_confidence_indicator(total_articles)
        st.plotly_chart(fig_conf, use_container_width=True)

        # 현재 감성 상태
        if gauge_value > 0.1:
            mood, mood_color = "긍정", "#27ae60"
        elif gauge_value < -0.1:
            mood, mood_color = "부정", "#e74c3c"
        else:
            mood, mood_color = "중립", "#f39c12"
        st.markdown(
            f"<div style='text-align:center; padding:10px;'>"
            f"<span style='font-size:1.5rem; font-weight:bold; color:{mood_color};'>"
            f"{mood} ({gauge_value:+.3f})</span></div>",
            unsafe_allow_html=True,
        )

    # ══════════════════════════════════════════════════════════
    # ROW 2: 타임프레임 카드
    # ══════════════════════════════════════════════════════════
    st.subheader("타임프레임별 감성")
    tf_cols = st.columns(len(SENTIMENT_TIMEFRAMES))
    for i, (tf_name, _) in enumerate(SENTIMENT_TIMEFRAMES.items()):
        stats = multi_tf.get(tf_name, {"avg": 0.0, "article_count": 0, "positive_ratio": 0.0, "momentum": 0.0})
        with tf_cols[i]:
            avg_val = stats["avg"]
            color = "#27ae60" if avg_val > 0.1 else ("#e74c3c" if avg_val < -0.1 else "#f39c12")
            st.markdown(
                f"<div style='text-align:center; padding:8px; border:2px solid {color}; border-radius:8px;'>"
                f"<b>{tf_name}</b><br>"
                f"<span style='font-size:1.3rem; color:{color};'>{avg_val:+.3f}</span><br>"
                f"<small>{stats['article_count']}건 | 긍정 {stats['positive_ratio']:.0%}</small>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # 탭: 타임라인 / 소스별 / 상관관계 / 키워드
    # ══════════════════════════════════════════════════════════
    tab1, tab2, tab3, tab4 = st.tabs(["타임라인", "소스별", "상관관계", "모멘텀"])

    # ── Tab 1: 타임라인 — 감성 + 이동평균 + 모멘텀 ────────
    with tab1:
        # 감성 타임라인
        chart_df = sentiment_df.copy()
        if "Score" not in chart_df.columns:
            chart_df["Score"] = chart_df[sent_col]
        chart_df = chart_df.reset_index(drop=True) if date_col != sentiment_df.index.name else chart_df.reset_index()
        if "Date" not in chart_df.columns and "date" in chart_df.columns:
            chart_df = chart_df.rename(columns={"date": "Date"})
        elif "Date" not in chart_df.columns:
            chart_df.columns = ["Date"] + list(chart_df.columns[1:])

        fig_timeline = sentiment_timeline(chart_df)
        st.plotly_chart(fig_timeline, use_container_width=True)

        # 이동평균 표시
        if sentiment_daily is not None and not sentiment_daily.empty:
            st.subheader("이동평균 추이")
            ma_cols = [c for c in sentiment_daily.columns if c.startswith("sent_ma")]
            if ma_cols:
                ma_chart_df = sentiment_daily[["sent_avg"] + ma_cols].dropna()
                st.line_chart(ma_chart_df, height=300)

    # ── Tab 2: 소스별 — 히트맵 ────────────────────────────
    with tab2:
        if "source" in sentiment_df.columns:
            fig_heat = sentiment_heatmap(sentiment_df)
            st.plotly_chart(fig_heat, use_container_width=True)

            # 소스별 통계 테이블
            st.subheader("소스별 감성 통계")
            source_stats = sentiment_df.groupby("source").agg(
                기사수=(sent_col, "count"),
                평균감성=(sent_col, "mean"),
                긍정비율=(sent_col, lambda s: (s > 0).sum() / max(len(s), 1)),
            ).round(3)
            if "reliability_weight" in sentiment_df.columns:
                rw = sentiment_df.groupby("source")["reliability_weight"].first()
                source_stats["신뢰도"] = rw
            st.dataframe(source_stats, use_container_width=True)
        else:
            st.info("소스 정보가 없습니다. 멀티소스 크롤링을 실행하세요.")

    # ── Tab 3: 상관관계 — 감성 vs 가격 듀얼차트 ──────────
    with tab3:
        if sentiment_daily is not None and price_df is not None and not price_df.empty:
            fig_corr = sentiment_price_correlation(sentiment_daily, price_df)
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("가격 데이터 또는 일별 감성 데이터가 필요합니다.")

    # ── Tab 4: 모멘텀 — 모멘텀 + 가속도 ──────────────────
    with tab4:
        if sentiment_daily is not None and not sentiment_daily.empty:
            fig_mom = sentiment_momentum_chart(sentiment_daily)
            st.plotly_chart(fig_mom, use_container_width=True)
        else:
            st.info("일별 감성 피처 데이터가 필요합니다.")

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # 긍정/부정/중립 비율
    # ══════════════════════════════════════════════════════════
    st.subheader("긍정 / 부정 / 중립 비율")
    scores = sentiment_df[sent_col]
    total = len(scores)
    if total > 0:
        n_pos = int((scores > 0.1).sum())
        n_neg = int((scores < -0.1).sum())
        n_neu = total - n_pos - n_neg

        ratio_cols = st.columns(3)
        with ratio_cols[0]:
            st.metric("긍정", f"{n_pos}건 ({n_pos/total:.1%})")
        with ratio_cols[1]:
            st.metric("부정", f"{n_neg}건 ({n_neg/total:.1%})")
        with ratio_cols[2]:
            st.metric("중립", f"{n_neu}건 ({n_neu/total:.1%})")

        ratio_data = pd.DataFrame({
            "구분": ["긍정", "부정", "중립"],
            "비율": [n_pos / total, n_neg / total, n_neu / total],
        })
        st.bar_chart(ratio_data.set_index("구분"), height=200)

    st.markdown("---")

    # ══════════════════════════════════════════════════════════
    # 최근 뉴스 피드 (소스 배지 + 본문 분석 표시)
    # ══════════════════════════════════════════════════════════
    st.subheader("최근 뉴스")
    news = _load_news(ticker_code)

    if news:
        for article in news[:30]:
            title = article.get("title", "제목 없음")
            date = article.get("date", article.get("published", ""))
            score = article.get("sentiment_score", article.get("score", None))
            url = article.get("url", article.get("link", ""))
            source = article.get("source", "")
            body = article.get("body_snippet", "")

            # 소스 배지
            source_badge = ""
            if source:
                source_badge = (
                    f'<span style="background:#34495e;color:white;padding:2px 6px;'
                    f'border-radius:4px;font-size:0.75rem;margin-right:4px;">{source}</span>'
                )

            # 감성 배지
            if score is not None:
                score = float(score)
                if score > 0.1:
                    badge = '<span style="background:#27ae60;color:white;padding:2px 8px;border-radius:4px;font-size:0.8rem;">긍정</span>'
                elif score < -0.1:
                    badge = '<span style="background:#e74c3c;color:white;padding:2px 8px;border-radius:4px;font-size:0.8rem;">부정</span>'
                else:
                    badge = '<span style="background:#f39c12;color:white;padding:2px 8px;border-radius:4px;font-size:0.8rem;">중립</span>'
                score_text = f" ({score:+.2f})"
            else:
                badge = ""
                score_text = ""

            # 본문 분석 표시
            body_indicator = ""
            if body:
                body_indicator = ' <span style="font-size:0.7rem;color:#7f8c8d;">[본문분석]</span>'

            date_text = f" | {date}" if date else ""
            if url:
                st.markdown(
                    f"{source_badge}{badge} **[{title}]({url})**{score_text}{body_indicator}{date_text}",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"{source_badge}{badge} **{title}**{score_text}{body_indicator}{date_text}",
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            "캐시된 뉴스가 없습니다. 뉴스 크롤링을 먼저 실행하세요.\n\n"
            "```bash\npython scripts/collect_data.py\n```"
        )
