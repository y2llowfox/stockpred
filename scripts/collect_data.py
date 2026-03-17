#!/usr/bin/env python3
"""CLI script to collect Korean stock OHLCV data, news articles, and run sentiment analysis."""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config.settings import TICKERS, RAW_DIR, PROCESSED_DIR, DATA_START_DATE
from src.data_collection.stock_data import StockDataCollector
from src.data_collection.news_crawler import NewsCrawler


def main():
    parser = argparse.ArgumentParser(
        description="Collect Korean stock OHLCV data, news articles, and sentiment analysis."
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default="all",
        help='Ticker code (e.g. "005930") or "all" for all configured tickers.',
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Start date in YYYYMMDD format (default: from settings).",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="End date in YYYYMMDD format (default: today).",
    )
    parser.add_argument(
        "--no-sentiment",
        action="store_true",
        help="Skip sentiment analysis (faster collection).",
    )
    args = parser.parse_args()

    collector = StockDataCollector()
    crawler = NewsCrawler()

    if args.ticker.lower() == "all":
        ticker_items = list(TICKERS.items())
    else:
        name = next(
            (n for n, c in TICKERS.items() if c == args.ticker),
            args.ticker,
        )
        ticker_items = [(name, args.ticker)]

    for name, code in ticker_items:
        # --- OHLCV ---
        print(f"[OHLCV] Collecting {name} ({code})...")
        start = args.start_date if args.start_date else DATA_START_DATE
        df = collector.collect(code, start_date=start, end_date=args.end_date)
        path = RAW_DIR / f"{code}_ohlcv.csv"
        df.to_csv(path)
        print(f"  Saved {len(df)} rows -> {path}")

        # --- News (with body extraction) ---
        print(f"[NEWS]  Crawling news for {name} ({code})...")
        articles = crawler.crawl_with_bodies(code)
        print(f"  Fetched {len(articles)} articles (cached if recent)")

        # --- Sentiment Analysis ---
        if not args.no_sentiment and articles:
            print(f"[SENT]  Running sentiment analysis for {name} ({code})...")
            try:
                from src.sentiment.news_sentiment import NewsSentimentAnalyzer
                from src.sentiment.sentiment_aggregator import SentimentAggregator

                analyzer = NewsSentimentAnalyzer()
                sentiment_df = analyzer.analyze_articles_deep(articles)

                if not sentiment_df.empty:
                    # 기사별 감성 CSV
                    sent_path = PROCESSED_DIR / f"{code}_sentiment.csv"
                    sentiment_df.to_csv(sent_path, index=False)
                    print(f"  Saved {len(sentiment_df)} sentiment rows -> {sent_path}")

                    # 일별 감성 피처 CSV
                    aggregator = SentimentAggregator()
                    daily_features = aggregator.compute_daily_features(sentiment_df)
                    if not daily_features.empty:
                        daily_path = PROCESSED_DIR / f"{code}_sentiment_daily.csv"
                        daily_features.to_csv(daily_path)
                        print(f"  Saved daily features -> {daily_path}")

                    # 멀티 타임프레임 요약 출력
                    multi_tf = aggregator.compute_multi_timeframe(sentiment_df)
                    gauge = aggregator.compute_gauge(multi_tf)
                    print(f"  Gauge: {gauge:+.4f}")
                else:
                    print("  No sentiment results produced.")

            except Exception as e:
                print(f"  [WARN] Sentiment analysis failed: {e}")

    print("\nData collection complete.")


if __name__ == "__main__":
    main()
