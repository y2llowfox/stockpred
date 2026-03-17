# StockPred - 한국 주식 예측 시스템

LSTM + XGBoost 앙상블 모델과 KR-FinBert 감성 분석을 결합한 한국 주식 가격 예측 및 매매 신호 생성 시스템입니다.

## 주요 기능

- **가격 예측** — Bidirectional LSTM + XGBoost 앙상블로 N일 후 주가 예측
- **감성 분석** — KR-FinBert-SC 모델로 멀티소스 뉴스 감성 분석 (제목+본문, 소스 신뢰도, 시간 감쇠 적용)
- **매매 신호** — ML 예측 + 기술적 지표 + 감성 점수를 가중 합산하여 BUY/SELL/HOLD 판단
- **실시간 시세** — 네이버 금융 크롤링으로 실시간 가격 조회
- **대시보드** — Streamlit 기반 멀티페이지 시각화 (캔들스틱, 예측 오버레이, 백테스트 등)

## 지원 종목

| 종목명 | 코드 |
|--------|------|
| 삼성전자 | 005930 |
| SK하이닉스 | 000660 |
| NAVER | 035420 |

## 프로젝트 구조

```
stockpred/
├── config/settings.py              # 전역 설정 (티커, 모델 파라미터, 경로)
├── src/
│   ├── data_collection/
│   │   ├── stock_data.py           # pykrx OHLCV 데이터 수집
│   │   ├── realtime_quote.py       # 네이버 금융 실시간 시세
│   │   ├── news_crawler.py         # 멀티소스 뉴스 크롤링 + 캐시
│   │   ├── news_sources.py         # 뉴스 소스 레지스트리
│   │   └── body_fetcher.py         # 기사 본문 추출
│   ├── preprocessing/
│   │   ├── data_cleaner.py         # 결측치/이상치 처리
│   │   └── feature_engineer.py     # 기술지표 14종 + 감성피처 12종
│   ├── models/
│   │   ├── lstm_model.py           # Bidirectional LSTM
│   │   ├── xgboost_model.py        # XGBoost 가격 회귀 + 방향 분류
│   │   ├── ensemble.py             # 가중 앙상블 (최적 가중치 탐색)
│   │   └── trainer.py              # End-to-end 학습 파이프라인
│   ├── signals/
│   │   └── signal_generator.py     # 복합 매매 신호 생성
│   ├── sentiment/
│   │   ├── news_sentiment.py       # KR-FinBert-SC 감성 분석
│   │   └── sentiment_aggregator.py # 멀티 타임프레임 집계 + 게이지
│   └── utils/metrics.py            # RMSE, MAPE, 샤프비율, 백테스트
├── scripts/
│   ├── collect_data.py             # 데이터 수집 CLI
│   ├── train_models.py             # 모델 학습 CLI
│   └── run_prediction.py           # 예측 실행 CLI
├── dashboard/
│   ├── app.py                      # Streamlit 진입점
│   ├── pages/                      # Overview, Prediction, Signals, Sentiment, Backtest
│   └── components/                 # 차트, 사이드바, KPI 카드
└── tests/                          # 단위 테스트
```

## 설치

```bash
git clone https://github.com/y2llowfox/stockpred.git
cd stockpred
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 사용법

### 1. 데이터 수집

```bash
# 전체 종목 OHLCV + 뉴스 + 감성 분석
python scripts/collect_data.py

# 특정 종목만
python scripts/collect_data.py --ticker 005930

# 감성 분석 생략 (빠른 수집)
python scripts/collect_data.py --no-sentiment
```

### 2. 모델 학습

```bash
# 전체 종목 LSTM + XGBoost 학습
python scripts/train_models.py

# 특정 종목만
python scripts/train_models.py --ticker 005930

# LSTM 에포크 조절
python scripts/train_models.py --epochs 50
```

### 3. 예측 실행

```bash
# 전체 종목 5일 예측
python scripts/run_prediction.py

# 특정 종목, 10일 예측
python scripts/run_prediction.py --ticker 005930 --days 10
```

### 4. 대시보드

```bash
streamlit run dashboard/app.py
```

## 모델 아키텍처

### LSTM
- Bidirectional LSTM (128 → 64 유닛) + Dropout(0.3)
- 입력 윈도우: 60일
- EarlyStopping + ReduceLROnPlateau

### XGBoost
- 가격 회귀: XGBRegressor (1000 estimators, max_depth=6)
- 방향 분류: XGBClassifier (binary:logistic)
- Early stopping (50 rounds)

### 앙상블
- LSTM + XGBoost 가중 결합 (MSE 최소화로 최적 가중치 탐색)
- 방향 예측: XGBoost(0.7) + 감성(0.3)

## 기술적 지표 (14종)

SMA(5/20/60/120), EMA(12/26), RSI(14), MACD(12/26/9), Stochastic(%K/%D), ROC(10), CCI(20), Williams %R(14), Bollinger Bands(20/2), ATR(14), OBV, Volume MA(20)

## 감성 분석

- **모델**: `snunlp/KR-FinBert-SC` (한국어 금융 특화 BERT)
- **소스**: Google RSS, 네이버 금융, 한국경제 RSS
- **심층 분석**: 제목(0.3) + 본문(0.7) 가중 결합, 소스 신뢰도, 시간 감쇠(반감기 24h)
- **타임프레임**: 당일, 1일, 3일, 7일, 14일

## 매매 신호

가중 복합 점수 = ML(0.5) + 기술적(0.3) + 감성(0.2)

| 조건 | 신호 |
|------|------|
| 복합 점수 >= 0.3 | BUY |
| 복합 점수 <= -0.3 | SELL |
| 그 외 | HOLD |

필터: 연속일 확인(2일), 거래량 필터(20MA x 1.2), 쿨다운(3일)

## 기술 스택

| 분류 | 기술 |
|------|------|
| 데이터 수집 | pykrx, requests, BeautifulSoup |
| 전처리 | pandas, numpy, ta |
| ML 모델 | TensorFlow/Keras, XGBoost, scikit-learn |
| 감성 분석 | Hugging Face Transformers, PyTorch |
| 대시보드 | Streamlit, Plotly |

## 라이선스

MIT License
