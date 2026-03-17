#!/usr/bin/env python3
"""CLI script to generate stock predictions and trading signals."""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config.settings import (
    TICKERS, MODEL_DIR, PROCESSED_DIR, LSTM_WINDOW,
    SIGNAL_BUY_THRESHOLD, SIGNAL_SELL_THRESHOLD,
    SIGNAL_WEIGHTS,
)
from src.data_collection.stock_data import StockDataCollector
from src.data_collection.realtime_quote import fetch_realtime_quote
from src.data_collection.news_crawler import NewsCrawler
from src.preprocessing.data_cleaner import DataCleaner
from src.preprocessing.feature_engineer import FeatureEngineer
from src.sentiment.news_sentiment import NewsSentimentAnalyzer
from src.sentiment.sentiment_aggregator import SentimentAggregator
from src.models.lstm_model import LSTMModel
from src.models.xgboost_model import XGBoostPriceModel
from src.models.ensemble import EnsemblePredictor

warnings.filterwarnings("ignore", category=FutureWarning)


def compute_ml_score(predicted_prices: np.ndarray, current_price: float) -> float:
    """Compute an ML-based score in [-1, 1] from predicted price trajectory."""
    avg_predicted = float(np.mean(predicted_prices))
    pct_change = (avg_predicted - current_price) / current_price
    score = float(np.clip(pct_change * 10, -1.0, 1.0))
    return score


def compute_sentiment_score(ticker_code: str) -> tuple[float, pd.DataFrame | None]:
    """뉴스 크롤링 + 감성 분석 실행 → 실제 sent_score 반환.

    Returns
    -------
    (sent_score, sentiment_daily_df)
    """
    try:
        crawler = NewsCrawler()
        articles = crawler.crawl_with_bodies(ticker_code)

        if not articles:
            print("  [감성] 뉴스 없음 → sent_score=0.0")
            return 0.0, None

        analyzer = NewsSentimentAnalyzer()
        sentiment_df = analyzer.analyze_articles_deep(articles)

        if sentiment_df.empty:
            print("  [감성] 분석 결과 없음 → sent_score=0.0")
            return 0.0, None

        # 멀티 타임프레임 집계
        aggregator = SentimentAggregator()
        multi_tf = aggregator.compute_multi_timeframe(sentiment_df)
        gauge = aggregator.compute_gauge(multi_tf)

        # ML용 일별 피처 생성
        daily_features = aggregator.compute_daily_features(sentiment_df)

        # 감성 CSV 저장
        sentiment_df.to_csv(PROCESSED_DIR / f"{ticker_code}_sentiment.csv", index=False)
        if not daily_features.empty:
            daily_features.to_csv(PROCESSED_DIR / f"{ticker_code}_sentiment_daily.csv")

        print(f"  [감성] 게이지={gauge:+.4f}, 기사={len(sentiment_df)}건")
        for tf_name, stats in multi_tf.items():
            if stats["article_count"] > 0:
                print(f"    {tf_name}: avg={stats['avg']:+.3f}, n={stats['article_count']}, mom={stats['momentum']:+.3f}")

        return gauge, daily_features

    except Exception as e:
        print(f"  [감성] 오류: {e}")
        return 0.0, None


def generate_signal(composite_score: float) -> str:
    """Convert a composite score to a buy/sell/hold signal."""
    if composite_score >= SIGNAL_BUY_THRESHOLD:
        return "BUY"
    elif composite_score <= SIGNAL_SELL_THRESHOLD:
        return "SELL"
    else:
        return "HOLD"


def main():
    parser = argparse.ArgumentParser(
        description="Generate Korean stock predictions and trading signals."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default="all",
        help='Ticker code (e.g. "005930") or "all" for all configured tickers.',
    )
    parser.add_argument(
        "--days",
        type=int,
        default=5,
        help="Prediction horizon in trading days (default: 5).",
    )
    args = parser.parse_args()

    collector = StockDataCollector()
    cleaner = DataCleaner()
    engineer = FeatureEngineer()

    if args.ticker.lower() == "all":
        codes = list(TICKERS.values())
    else:
        codes = [args.ticker]

    for code in codes:
        name = next((n for n, c in TICKERS.items() if c == code), code)
        print(f"\n{'='*60}")
        print(f"Predictions for {name} ({code})  |  Horizon: {args.days} days")
        print(f"{'='*60}")

        try:
            # Fetch realtime quote from Naver Finance
            print(f"\n[실시간 시세 크롤링 중...]")
            quote = fetch_realtime_quote(code)
            rt_price = quote["price"]
            rt_change = quote["change"]
            rt_pct = quote["change_pct"]
            print(f"  현재가: {rt_price:,}원 (전일대비 {rt_change:+,}원, {rt_pct:+.2f}%)")
            print(f"  시가: {quote['open']:,}  고가: {quote['high']:,}  저가: {quote['low']:,}  거래량: {quote['volume']:,}")

            # ── 감성 분석 (실제 값 계산) ──────────────────────
            print(f"\n[감성 분석 중...]")
            sent_score, sentiment_daily = compute_sentiment_score(code)

            # Load and prepare data (감성 피처 포함)
            df = collector.load_raw(code)
            df = cleaner.clean(df)
            df = engineer.build_features(df, sentiment_daily=sentiment_daily)

            feature_cols = list(df.columns)
            X_all = df[feature_cols].values

            # Use realtime price as current
            current_price = rt_price if rt_price > 0 else float(df["Close"].iloc[-1])

            # --- Load LSTM model ---
            lstm_path = str(MODEL_DIR / f"{code}_lstm.keras")
            lstm_model = LSTMModel(n_features=len(feature_cols))
            lstm_model.load(lstm_path)

            # Normalise
            mean = X_all.mean(axis=0)
            std = X_all.std(axis=0) + 1e-8
            X_norm = (X_all - mean) / std

            # Generate multi-step LSTM predictions
            lstm_returns = []
            seq = X_norm[-LSTM_WINDOW:].copy()
            for _ in range(args.days):
                inp = seq.reshape(1, LSTM_WINDOW, -1)
                r = lstm_model.predict(inp)[0]
                lstm_returns.append(r)
                new_row = seq[-1].copy()
                seq = np.vstack([seq[1:], new_row])

            # --- Load XGBoost model ---
            xgb_path = str(MODEL_DIR / f"{code}_xgboost.joblib")
            xgb_model = XGBoostPriceModel()
            xgb_model.load(xgb_path)

            # Generate multi-step XGBoost predictions
            xgb_returns = []
            last_features = X_all[-1:].copy()
            for _ in range(args.days):
                r = xgb_model.predict(last_features)[0]
                xgb_returns.append(r)

            lstm_returns = np.array(lstm_returns)
            xgb_returns = np.array(xgb_returns)

            # Convert returns to cumulative prices
            lstm_preds = current_price * np.cumprod(1 + lstm_returns)
            xgb_preds = current_price * np.cumprod(1 + xgb_returns)

            # Ensemble
            weights = np.array([0.5, 0.5])
            ensemble_preds = EnsemblePredictor.predict_price(
                lstm_preds, xgb_preds, weights
            )

            # --- Prediction table ---
            print(f"\nCurrent Price: {current_price:,.0f} KRW\n")
            print(f"{'Day':>4}  {'LSTM':>12}  {'XGBoost':>12}  {'Ensemble':>12}  {'Change':>8}")
            print("-" * 56)
            for i in range(args.days):
                change_pct = (ensemble_preds[i] - current_price) / current_price * 100
                print(
                    f"{i+1:>4}  "
                    f"{lstm_preds[i]:>12,.0f}  "
                    f"{xgb_preds[i]:>12,.0f}  "
                    f"{ensemble_preds[i]:>12,.0f}  "
                    f"{change_pct:>+7.2f}%"
                )

            # --- Composite Signal (ML + Sentiment) ---
            ml_score = compute_ml_score(ensemble_preds, current_price)
            w = SIGNAL_WEIGHTS
            composite = w["ml"] * ml_score + w["sentiment"] * sent_score
            signal = generate_signal(composite)

            print(f"\nML Score   : {ml_score:+.4f}")
            print(f"Sent Score : {sent_score:+.4f}")
            print(f"Composite  : {composite:+.4f}")
            print(f"Signal     : {signal}")

            # --- Save predictions ---
            dates = pd.bdate_range(
                start=df.index[-1] + pd.Timedelta(days=1),
                periods=args.days,
            )
            pred_df = pd.DataFrame({
                "predicted": ensemble_preds,
                "pred_lstm": lstm_preds,
                "pred_xgb": xgb_preds,
            }, index=dates)
            pred_df.index.name = "Date"

            recent_actual = df[["Close"]].tail(60).rename(columns={"Close": "actual"})
            full_pred = pd.concat([
                recent_actual.assign(predicted=np.nan, pred_lstm=np.nan, pred_xgb=np.nan),
                pred_df.assign(actual=np.nan),
            ])
            full_pred.index.name = "Date"
            pred_path = PROCESSED_DIR / f"{code}_predictions.csv"
            full_pred.to_csv(pred_path)
            print(f"Saved predictions -> {pred_path}")

            # --- Save signals (실제 감성 점수 포함) ---
            sig_df = pd.DataFrame({
                "signal": [signal] * args.days,
                "composite_score": [composite] * args.days,
                "ml_score": [ml_score] * args.days,
                "tech_score": [0.0] * args.days,
                "sent_score": [sent_score] * args.days,
                "price": ensemble_preds,
            }, index=dates)
            sig_df.index.name = "Date"
            sig_path = PROCESSED_DIR / f"{code}_signals.csv"
            sig_df.to_csv(sig_path)
            print(f"Saved signals -> {sig_path}")

        except FileNotFoundError as e:
            print(f"  [ERROR] Missing data or model file: {e}")
        except Exception as e:
            print(f"  [ERROR] {e}")

    print()


if __name__ == "__main__":
    main()
