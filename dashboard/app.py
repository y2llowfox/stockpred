"""주식 예측 대시보드 — Streamlit 멀티페이지 진입점."""

import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가하여 config / src 임포트 가능
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from config.settings import TICKERS

# ── 페이지 설정 ─────────────────────────────────────────────
st.set_page_config(
    page_title="주식 예측 대시보드",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── 세션 스테이트 초기화 ────────────────────────────────────
if "selected_ticker_name" not in st.session_state:
    st.session_state["selected_ticker_name"] = list(TICKERS.keys())[0]
if "selected_ticker_code" not in st.session_state:
    st.session_state["selected_ticker_code"] = TICKERS[st.session_state["selected_ticker_name"]]

# ── 사이드바: 종목 선택 ────────────────────────────────────
st.sidebar.title("주식 예측 대시보드")
st.sidebar.markdown("---")

ticker_name = st.sidebar.selectbox(
    "종목 선택",
    options=list(TICKERS.keys()),
    index=list(TICKERS.keys()).index(st.session_state["selected_ticker_name"]),
)
st.session_state["selected_ticker_name"] = ticker_name
st.session_state["selected_ticker_code"] = TICKERS[ticker_name]

st.sidebar.markdown(f"**종목 코드:** `{TICKERS[ticker_name]}`")
st.sidebar.markdown("---")

# ── 사이드바: 페이지 내비게이션 ─────────────────────────────
PAGE_OPTIONS = ["Overview", "Prediction", "Signals", "Sentiment", "Backtest"]
selected_page = st.sidebar.radio("페이지", PAGE_OPTIONS, index=0)

st.sidebar.markdown("---")
st.sidebar.caption("v1.0 · 한국 주식 예측 시스템")

# ── 페이지 라우팅 ───────────────────────────────────────────
from dashboard.pages import overview, prediction, signals, sentiment, backtest  # noqa: E402

PAGE_MAP = {
    "Overview": overview.render,
    "Prediction": prediction.render,
    "Signals": signals.render,
    "Sentiment": sentiment.render,
    "Backtest": backtest.render,
}

PAGE_MAP[selected_page]()
