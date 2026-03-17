"""KPI 메트릭 카드 컴포넌트."""

from typing import Any, Dict

import streamlit as st


def render_kpi_cards(metrics: Dict[str, Any]) -> None:
    """주요 KPI를 st.metric 카드 행으로 렌더링.

    Parameters
    ----------
    metrics : dict with optional keys:
        - current_price : float
        - predicted_price : float
        - change_pct : float  (예: 2.35 -> +2.35 %)
        - signal : str  ("BUY" / "SELL" / "HOLD")
        - model_accuracy : float  (0-1 범위 또는 0-100)
        - sentiment_score : float  (-1 ~ +1)
    """
    cols = st.columns(6)

    # 1) 현재가
    with cols[0]:
        price = metrics.get("current_price")
        if price is not None:
            st.metric("현재가", f"{price:,.0f}원")
        else:
            st.metric("현재가", "N/A")

    # 2) 예측가
    with cols[1]:
        pred = metrics.get("predicted_price")
        if pred is not None:
            st.metric("예측가", f"{pred:,.0f}원")
        else:
            st.metric("예측가", "N/A")

    # 3) 변동률
    with cols[2]:
        change = metrics.get("change_pct")
        if change is not None:
            st.metric("변동률", f"{change:+.2f}%", delta=f"{change:+.2f}%")
        else:
            st.metric("변동률", "N/A")

    # 4) 매매 신호
    with cols[3]:
        signal = metrics.get("signal", "N/A")
        color_map = {"BUY": "🔴", "SELL": "🔵", "HOLD": "⚪"}
        icon = color_map.get(signal, "")
        st.metric("매매 신호", f"{icon} {signal}")

    # 5) 모델 정확도
    with cols[4]:
        acc = metrics.get("model_accuracy")
        if acc is not None:
            display_acc = acc if acc > 1 else acc * 100
            st.metric("모델 정확도", f"{display_acc:.1f}%")
        else:
            st.metric("모델 정확도", "N/A")

    # 6) 감성 점수
    with cols[5]:
        sent = metrics.get("sentiment_score")
        if sent is not None:
            label = "긍정" if sent > 0.1 else ("부정" if sent < -0.1 else "중립")
            st.metric("감성 점수", f"{sent:+.2f} ({label})")
        else:
            st.metric("감성 점수", "N/A")
