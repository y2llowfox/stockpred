"""사이드바 컴포넌트 — 종목 선택, 날짜 범위, 새로고침."""

from datetime import date, timedelta

import streamlit as st

from config.settings import TICKERS


def render_sidebar() -> dict:
    """사이드바를 렌더링하고 사용자 선택 값을 딕셔너리로 반환한다.

    Returns
    -------
    dict
        - ticker_name : str  (예: "삼성전자")
        - ticker_code : str  (예: "005930")
        - start_date  : date
        - end_date    : date
        - refresh     : bool (새로고침 버튼 클릭 여부)
    """
    st.sidebar.markdown("### 설정")

    # ── 종목 선택 ───────────────────────────────────────────
    ticker_name = st.sidebar.selectbox(
        "종목 선택",
        options=list(TICKERS.keys()),
        index=0,
        key="sidebar_ticker",
    )
    ticker_code = TICKERS[ticker_name]

    # ── 날짜 범위 ───────────────────────────────────────────
    default_end = date.today()
    default_start = default_end - timedelta(days=180)

    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("시작일", value=default_start, key="sidebar_start")
    with col2:
        end_date = st.date_input("종료일", value=default_end, key="sidebar_end")

    if start_date > end_date:
        st.sidebar.error("시작일이 종료일보다 늦습니다.")

    # ── 새로고침 ────────────────────────────────────────────
    refresh = st.sidebar.button("새로고침", use_container_width=True)

    # ── 세션 스테이트 동기화 ────────────────────────────────
    st.session_state["selected_ticker_name"] = ticker_name
    st.session_state["selected_ticker_code"] = ticker_code

    return {
        "ticker_name": ticker_name,
        "ticker_code": ticker_code,
        "start_date": start_date,
        "end_date": end_date,
        "refresh": refresh,
    }
