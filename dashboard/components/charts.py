"""Plotly 차트 컴포넌트 — 캔들스틱, 예측, 신호, 감성, 백테스트, 감성 게이지."""

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── 공통 레이아웃 ───────────────────────────────────────────
_LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    margin=dict(l=40, r=40, t=50, b=40),
    font=dict(family="Malgun Gothic, NanumGothic, sans-serif", size=12),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def _apply_layout(fig: go.Figure, title: str, height: int = 500) -> go.Figure:
    fig.update_layout(title=title, height=height, **_LAYOUT_DEFAULTS)
    return fig


# ── 1) 캔들스틱 + 거래량 ────────────────────────────────────
def candlestick_chart(df: pd.DataFrame, title: str = "주가 차트") -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )
    fig.add_trace(
        go.Candlestick(
            x=df["Date"] if "Date" in df.columns else df.index,
            open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"],
            name="주가",
            increasing_line_color="#e74c3c",
            decreasing_line_color="#3498db",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=df["Date"] if "Date" in df.columns else df.index,
            y=df["Volume"],
            name="거래량",
            marker_color="rgba(100,100,100,0.4)",
        ),
        row=2, col=1,
    )
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)
    fig.update_yaxes(title_text="가격 (원)", row=1, col=1)
    fig.update_yaxes(title_text="거래량", row=2, col=1)
    return _apply_layout(fig, title, height=600)


# ── 2) 예측 오버레이 ────────────────────────────────────────
def prediction_overlay_chart(
    df: pd.DataFrame,
    predictions: pd.DataFrame,
    title: str = "주가 + 예측",
) -> go.Figure:
    fig = candlestick_chart(df, title)
    pred_x = predictions["Date"] if "Date" in predictions.columns else predictions.index
    fig.add_trace(
        go.Scatter(
            x=pred_x,
            y=predictions["Predicted"],
            mode="lines",
            name="예측",
            line=dict(color="#f39c12", width=2, dash="dot"),
        ),
        row=1, col=1,
    )
    return fig


# ── 3) 매매 신호 차트 ───────────────────────────────────────
def signal_chart(df: pd.DataFrame, signals_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"] if "Date" in df.columns else df.index,
            y=df["Close"],
            mode="lines",
            name="종가",
            line=dict(color="#2c3e50", width=1.5),
        )
    )

    buys = signals_df[signals_df["Signal"] == "BUY"]
    sells = signals_df[signals_df["Signal"] == "SELL"]

    if not buys.empty:
        fig.add_trace(
            go.Scatter(
                x=buys["Date"] if "Date" in buys.columns else buys.index,
                y=buys["Price"],
                mode="markers",
                name="매수",
                marker=dict(symbol="triangle-up", size=12, color="#e74c3c"),
            )
        )
    if not sells.empty:
        fig.add_trace(
            go.Scatter(
                x=sells["Date"] if "Date" in sells.columns else sells.index,
                y=sells["Price"],
                mode="markers",
                name="매도",
                marker=dict(symbol="triangle-down", size=12, color="#3498db"),
            )
        )
    return _apply_layout(fig, "매매 신호 차트")


# ── 4) 감성 타임라인 ────────────────────────────────────────
def sentiment_timeline(sentiment_df: pd.DataFrame) -> go.Figure:
    colors = [
        "#27ae60" if s >= 0 else "#e74c3c"
        for s in sentiment_df["Score"]
    ]
    fig = go.Figure(
        go.Bar(
            x=sentiment_df["Date"] if "Date" in sentiment_df.columns else sentiment_df.index,
            y=sentiment_df["Score"],
            marker_color=colors,
            name="감성 점수",
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    return _apply_layout(fig, "일별 감성 점수", height=400)


# ── 5) 수익 곡선 ────────────────────────────────────────────
def equity_curve_chart(
    equity: pd.DataFrame,
    benchmark: pd.DataFrame,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity["Date"] if "Date" in equity.columns else equity.index,
            y=equity["Value"],
            mode="lines",
            name="전략",
            line=dict(color="#e74c3c", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=benchmark["Date"] if "Date" in benchmark.columns else benchmark.index,
            y=benchmark["Value"],
            mode="lines",
            name="바이앤홀드",
            line=dict(color="#3498db", width=2, dash="dash"),
        )
    )
    fig.update_yaxes(title_text="수익률 (%)")
    return _apply_layout(fig, "전략 수익 곡선")


# ── 6) 피처 중요도 ──────────────────────────────────────────
def feature_importance_chart(importances: Dict[str, float]) -> go.Figure:
    sorted_items = sorted(importances.items(), key=lambda x: x[1])
    names = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker_color="#8e44ad",
        )
    )
    fig.update_xaxes(title_text="중요도")
    return _apply_layout(fig, "피처 중요도", height=max(350, len(names) * 25 + 100))


# ══════════════════════════════════════════════════════════════
# 감성 게이지 고도화 차트 (Phase 4)
# ══════════════════════════════════════════════════════════════

# ── 7) 스피도미터 게이지 ─────────────────────────────────────
def sentiment_gauge_chart(gauge_value: float, title: str = "감성 게이지") -> go.Figure:
    """Plotly Indicator 스피도미터 — 빨강/노랑/초록 밴드.

    Parameters
    ----------
    gauge_value : float in [-1, 1]
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=gauge_value,
        number={"suffix": "", "font": {"size": 36}},
        title={"text": title, "font": {"size": 18}},
        gauge={
            "axis": {"range": [-1, 1], "tickwidth": 1, "tickcolor": "#2c3e50"},
            "bar": {"color": "#2c3e50", "thickness": 0.3},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "#bdc3c7",
            "steps": [
                {"range": [-1, -0.3], "color": "#e74c3c"},
                {"range": [-0.3, -0.1], "color": "#f39c12"},
                {"range": [-0.1, 0.1], "color": "#f1c40f"},
                {"range": [0.1, 0.3], "color": "#2ecc71"},
                {"range": [0.3, 1], "color": "#27ae60"},
            ],
            "threshold": {
                "line": {"color": "#2c3e50", "width": 4},
                "thickness": 0.75,
                "value": gauge_value,
            },
        },
    ))
    fig.update_layout(height=300, margin=dict(l=30, r=30, t=60, b=30))
    return fig


# ── 8) 감성 히트맵 (시간 × 소스) ────────────────────────────
def sentiment_heatmap(sentiment_df: pd.DataFrame) -> go.Figure:
    """시간 × 소스 히트맵 (발산 색상).

    sentiment_df : DataFrame with date, source, sentiment_score columns
    """
    if sentiment_df.empty or "source" not in sentiment_df.columns:
        fig = go.Figure()
        fig.add_annotation(text="데이터 없음", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return _apply_layout(fig, "소스별 감성 히트맵", height=400)

    df = sentiment_df.copy()
    df["date_str"] = pd.to_datetime(df["date"]).dt.strftime("%m-%d")

    score_col = "final_score" if "final_score" in df.columns else "sentiment_score"
    pivot = df.pivot_table(values=score_col, index="source", columns="date_str", aggfunc="mean")
    pivot = pivot.fillna(0)

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdYlGn",
        zmid=0,
        colorbar=dict(title="감성"),
    ))
    return _apply_layout(fig, "소스별 감성 히트맵", height=400)


# ── 9) 감성 × 가격 상관관계 (듀얼 축) ───────────────────────
def sentiment_price_correlation(
    sentiment_daily: pd.DataFrame,
    price_df: pd.DataFrame,
    title: str = "감성 vs 주가",
) -> go.Figure:
    """듀얼 축 — 가격(라인) + 감성(바) 오버레이.

    sentiment_daily : DataFrame with date(index), sent_avg
    price_df : DataFrame with Close column and DatetimeIndex
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # 가격 라인
    fig.add_trace(
        go.Scatter(
            x=price_df.index,
            y=price_df["Close"],
            mode="lines",
            name="종가",
            line=dict(color="#2c3e50", width=2),
        ),
        secondary_y=False,
    )

    # 감성 바
    if not sentiment_daily.empty:
        s_dates = sentiment_daily.index if "sent_avg" in sentiment_daily.columns else []
        s_vals = sentiment_daily["sent_avg"] if "sent_avg" in sentiment_daily.columns else []

        colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in s_vals]
        fig.add_trace(
            go.Bar(
                x=s_dates,
                y=s_vals,
                marker_color=colors,
                name="감성 점수",
                opacity=0.6,
            ),
            secondary_y=True,
        )

    fig.update_yaxes(title_text="가격 (원)", secondary_y=False)
    fig.update_yaxes(title_text="감성 점수", secondary_y=True, range=[-1, 1])
    return _apply_layout(fig, title, height=500)


# ── 10) 신뢰도 신호등 ───────────────────────────────────────
def sentiment_confidence_indicator(article_count: int) -> go.Figure:
    """기사 수 기반 신호등 (빨/노/초).

    빨강: <5건, 노랑: 5-15건, 초록: >15건
    """
    if article_count >= 15:
        color = "#27ae60"
        label = "높음"
    elif article_count >= 5:
        color = "#f39c12"
        label = "보통"
    else:
        color = "#e74c3c"
        label = "낮음"

    fig = go.Figure(go.Indicator(
        mode="number+delta",
        value=article_count,
        number={"font": {"size": 48, "color": color}},
        title={"text": f"신뢰도: {label}", "font": {"size": 16}},
    ))
    fig.update_layout(height=200, margin=dict(l=20, r=20, t=60, b=20))
    return fig


# ── 11) 모멘텀 + 가속도 차트 ────────────────────────────────
def sentiment_momentum_chart(sentiment_daily: pd.DataFrame) -> go.Figure:
    """모멘텀 + 가속도 라인 차트.

    sentiment_daily : DataFrame with sent_momentum_1d, sent_acceleration
    """
    if sentiment_daily.empty:
        fig = go.Figure()
        fig.add_annotation(text="데이터 없음", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return _apply_layout(fig, "감성 모멘텀", height=400)

    dates = sentiment_daily.index
    fig = go.Figure()

    if "sent_momentum_1d" in sentiment_daily.columns:
        fig.add_trace(go.Scatter(
            x=dates, y=sentiment_daily["sent_momentum_1d"],
            mode="lines", name="모멘텀 (1일)",
            line=dict(color="#3498db", width=2),
        ))
    if "sent_momentum_3d" in sentiment_daily.columns:
        fig.add_trace(go.Scatter(
            x=dates, y=sentiment_daily["sent_momentum_3d"],
            mode="lines", name="모멘텀 (3일)",
            line=dict(color="#9b59b6", width=2, dash="dot"),
        ))
    if "sent_acceleration" in sentiment_daily.columns:
        fig.add_trace(go.Scatter(
            x=dates, y=sentiment_daily["sent_acceleration"],
            mode="lines", name="가속도",
            line=dict(color="#e67e22", width=1.5, dash="dash"),
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    return _apply_layout(fig, "감성 모멘텀 & 가속도", height=400)
