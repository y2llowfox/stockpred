"""Tests for the NewsSentimentAnalyzer — 기본 + 심층 분석 + 멀티 타임프레임."""

import os
import sys
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def _mock_analyzer():
    """공통 mock 설정 후 NewsSentimentAnalyzer 인스턴스 반환."""
    with patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification") as mock_model_cls, \
         patch("src.sentiment.news_sentiment.AutoTokenizer") as mock_tokenizer_cls:

        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[101, 2003, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        # Mock model: returns logits for 3 classes [negative, neutral, positive]
        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_model = MagicMock()
        mock_model.return_value = mock_output
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer
        return NewsSentimentAnalyzer()


class TestAnalyzeText:
    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_analyze_text_returns_float(self, mock_tokenizer_cls, mock_model_cls):
        """analyze_text should return a float in [-1, 1]."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[101, 2003, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_model = MagicMock()
        mock_model.return_value = mock_output
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()
        score = analyzer.analyze_text("삼성전자 실적 호조")

        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0

    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_analyze_text_detailed_returns_dict(self, mock_tokenizer_cls, mock_model_cls):
        """analyze_text_detailed should return dict with score, confidence, probs."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[101, 2003, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_model = MagicMock()
        mock_model.return_value = mock_output
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()
        result = analyzer.analyze_text_detailed("삼성전자 실적 호조")

        assert isinstance(result, dict)
        assert "score" in result
        assert "confidence" in result
        assert "probs" in result
        assert -1.0 <= result["score"] <= 1.0
        assert 0.0 <= result["confidence"] <= 1.0


class TestAggregateDaily:
    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_aggregate_daily(self, mock_tokenizer_cls, mock_model_cls):
        """aggregate_daily should produce expected columns."""
        mock_tokenizer_cls.from_pretrained.return_value = MagicMock()
        mock_model = MagicMock()
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()

        sentiment_df = pd.DataFrame({
            "date": pd.to_datetime([
                "2024-06-01", "2024-06-01", "2024-06-01",
                "2024-06-02", "2024-06-02",
            ]),
            "title": ["a", "b", "c", "d", "e"],
            "sentiment_score": [0.5, -0.2, 0.3, -0.8, 0.1],
        })

        result = analyzer.aggregate_daily(sentiment_df)

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"date", "avg_sentiment", "positive_ratio",
                         "sentiment_ma3", "sentiment_ma5"}
        assert expected_cols.issubset(set(result.columns))
        assert len(result) == 2


class TestDeepAnalysis:
    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_analyze_article_deep(self, mock_tokenizer_cls, mock_model_cls):
        """analyze_article_deep should return weighted & decayed score."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[101, 2003, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_model = MagicMock()
        mock_model.return_value = mock_output
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()
        article = {
            "title": "삼성전자 실적 호조",
            "body_snippet": "삼성전자가 올해 반도체 실적에서 큰 성과를 거두었다. 시장 예상을 상회하는 실적이다.",
            "source": "한국경제",
            "date": "2024-06-01 10:00",
            "reliability_weight": 1.0,
        }
        result = analyzer.analyze_article_deep(article)

        assert isinstance(result, dict)
        assert "score" in result
        assert "weighted_score" in result
        assert "confidence" in result
        assert "decay_factor" in result
        assert "final_score" in result
        assert 0.0 <= result["decay_factor"] <= 1.0

    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_analyze_articles_deep_batch(self, mock_tokenizer_cls, mock_model_cls):
        """analyze_articles_deep should produce expected DataFrame columns."""
        mock_tokenizer = MagicMock()
        # Support variable batch sizes
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[101, 2003, 102]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        mock_tokenizer_cls.from_pretrained.return_value = mock_tokenizer

        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[0.1, 0.2, 0.7]])
        mock_model = MagicMock()
        mock_model.return_value = mock_output
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()
        articles = [
            {"title": "삼성전자 호실적", "date": "2024-06-01 10:00", "source": "한국경제",
             "body_snippet": "", "reliability_weight": 1.0},
            {"title": "반도체 불황", "date": "2024-06-01 11:00", "source": "매일경제",
             "body_snippet": "반도체 시장이 크게 위축되고 있다.", "reliability_weight": 1.0},
        ]
        result = analyzer.analyze_articles_deep(articles)

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"date", "title", "source", "sentiment_score",
                         "weighted_score", "confidence", "final_score"}
        assert expected_cols.issubset(set(result.columns))


class TestMultiTimeframe:
    @patch("src.sentiment.news_sentiment.AutoModelForSequenceClassification")
    @patch("src.sentiment.news_sentiment.AutoTokenizer")
    def test_aggregate_multi_timeframe(self, mock_tokenizer_cls, mock_model_cls):
        """aggregate_multi_timeframe should return stats per timeframe."""
        mock_tokenizer_cls.from_pretrained.return_value = MagicMock()
        mock_model = MagicMock()
        mock_model.eval = MagicMock()
        mock_model.to = MagicMock(return_value=mock_model)
        mock_model_cls.from_pretrained.return_value = mock_model

        from src.sentiment.news_sentiment import NewsSentimentAnalyzer

        analyzer = NewsSentimentAnalyzer()

        now = pd.Timestamp.now()
        sentiment_df = pd.DataFrame({
            "date": [now - pd.Timedelta(hours=i) for i in range(24)],
            "sentiment_score": np.random.uniform(-1, 1, 24),
        })

        result = analyzer.aggregate_multi_timeframe(sentiment_df)

        assert isinstance(result, dict)
        for tf_name in ["intraday", "1d", "3d", "7d", "14d"]:
            assert tf_name in result
            stats = result[tf_name]
            assert "avg" in stats
            assert "article_count" in stats
            assert "positive_ratio" in stats
            assert "momentum" in stats
            assert "volatility" in stats


class TestSentimentAggregator:
    def test_compute_gauge(self):
        """SentimentAggregator.compute_gauge should return a float in [-1, 1]."""
        from src.sentiment.sentiment_aggregator import SentimentAggregator

        aggregator = SentimentAggregator()
        multi_tf = {
            "intraday": {"avg": 0.5, "article_count": 20, "positive_ratio": 0.8, "momentum": 0.1, "volatility": 0.2},
            "1d": {"avg": 0.3, "article_count": 10, "positive_ratio": 0.7, "momentum": 0.05, "volatility": 0.3},
            "3d": {"avg": 0.2, "article_count": 30, "positive_ratio": 0.6, "momentum": 0.02, "volatility": 0.25},
            "7d": {"avg": 0.1, "article_count": 50, "positive_ratio": 0.55, "momentum": 0.0, "volatility": 0.2},
            "14d": {"avg": 0.0, "article_count": 80, "positive_ratio": 0.5, "momentum": -0.01, "volatility": 0.15},
        }
        gauge = aggregator.compute_gauge(multi_tf)

        assert isinstance(gauge, float)
        assert -1.0 <= gauge <= 1.0

    def test_compute_daily_features(self):
        """compute_daily_features should produce expected ML feature columns."""
        from src.sentiment.sentiment_aggregator import SentimentAggregator

        aggregator = SentimentAggregator()
        now = pd.Timestamp.now()
        sentiment_df = pd.DataFrame({
            "date": [now - pd.Timedelta(days=i) for i in range(14)],
            "sentiment_score": np.random.uniform(-1, 1, 14),
        })
        result = aggregator.compute_daily_features(sentiment_df)

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"sent_avg", "sent_ma3", "sent_ma5", "sent_ma7",
                         "sent_momentum_1d", "sent_momentum_3d", "sent_acceleration",
                         "sent_volume", "sent_positive_ratio"}
        assert expected_cols.issubset(set(result.columns))

    def test_detect_divergence(self):
        """detect_divergence should flag sentiment-price direction mismatches."""
        from src.sentiment.sentiment_aggregator import SentimentAggregator

        aggregator = SentimentAggregator()
        dates = pd.date_range("2024-06-01", periods=10, freq="D")

        sentiment_df = pd.DataFrame({
            "date": dates,
            "sentiment_score": [0.5, 0.3, 0.1, -0.2, -0.5, -0.3, 0.1, 0.4, 0.6, 0.2],
        })
        price_df = pd.DataFrame({
            "Close": [100, 102, 104, 106, 108, 106, 104, 102, 100, 98],
        }, index=dates)

        result = aggregator.detect_divergence(sentiment_df, price_df)
        assert isinstance(result, pd.DataFrame)
        assert "divergence" in result.columns
