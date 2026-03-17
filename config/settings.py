"""전역 설정 — 티커, 모델 파라미터, 경로."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 프로젝트 경로 ──────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"

for d in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── 종목 설정 ──────────────────────────────────────────────
TICKERS = {
    "삼성전자": "005930",
    "SK하이닉스": "000660",
    "NAVER": "035420",
}

# ── 데이터 수집 ────────────────────────────────────────────
DATA_START_DATE = "20200101"
DATA_YEARS = 5  # 최근 N년

# ── 기술적 지표 파라미터 ───────────────────────────────────
SMA_WINDOWS = [5, 20, 60, 120]
EMA_WINDOWS = [12, 26]
RSI_PERIOD = 14
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
STOCH_PERIOD = 14
STOCH_SMOOTH = 3
ROC_PERIOD = 10
CCI_PERIOD = 20
WILLIAMS_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2
ATR_PERIOD = 14
VOLUME_MA_PERIOD = 20

# ── LSTM 모델 ─────────────────────────────────────────────
LSTM_WINDOW = 60
LSTM_UNITS_1 = 128
LSTM_UNITS_2 = 64
LSTM_DROPOUT = 0.3
LSTM_DENSE = 32
LSTM_EPOCHS = 200
LSTM_BATCH_SIZE = 32
LSTM_PATIENCE = 15
LSTM_LR = 0.001

# ── XGBoost ────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
}
XGB_EARLY_STOPPING = 50

# ── 앙상블 ─────────────────────────────────────────────────
ENSEMBLE_DIRECTION_WEIGHTS = {"xgb": 0.7, "sentiment": 0.3}

# ── 매매 신호 ──────────────────────────────────────────────
SIGNAL_WEIGHTS = {"ml": 0.5, "technical": 0.3, "sentiment": 0.2}
SIGNAL_BUY_THRESHOLD = 0.3
SIGNAL_SELL_THRESHOLD = -0.3
SIGNAL_CONSECUTIVE_DAYS = 2
SIGNAL_VOLUME_MULTIPLIER = 1.2
SIGNAL_COOLDOWN_DAYS = 3

# ── 감성 분석 ──────────────────────────────────────────────
SENTIMENT_MODEL = "snunlp/KR-FinBert-SC"
SENTIMENT_MA_WINDOWS = [3, 5]
NEWS_MAX_PAGES = 10

# ── 멀티소스 뉴스 수집 ───────────────────────────────────
NEWS_SOURCES_ENABLED = ["google_rss", "naver_finance_section", "hankyung_rss"]
NEWS_BODY_FETCH_ENABLED = True
NEWS_BODY_MAX_CHARS = 300
SOURCE_RELIABILITY = {
    "한국경제": 1.0, "매일경제": 1.0, "연합뉴스": 0.9,
    "네이버금융": 0.9, "google_rss": 0.7,
}
SENTIMENT_RECENCY_DECAY_HALFLIFE_HOURS = 24
SENTIMENT_TIMEFRAMES = {"intraday": 0, "1d": 1, "3d": 3, "7d": 7, "14d": 14}

# ── 학습/평가 ──────────────────────────────────────────────
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
