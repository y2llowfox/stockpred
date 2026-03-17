"""Tests for multi-source news crawling."""

import os
import sys
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class TestGoogleRSSSource:
    @patch("src.data_collection.news_sources.requests.get")
    def test_fetch_returns_articles(self, mock_get):
        """GoogleRSSSource.fetch should return list of article dicts."""
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss><channel>
            <item>
                <title>삼성전자 주가 상승 - 한국경제</title>
                <link>https://example.com/1</link>
                <pubDate>Mon, 01 Jun 2024 10:00:00 GMT</pubDate>
                <source>한국경제</source>
            </item>
            <item>
                <title>반도체 업황 개선 - 매일경제</title>
                <link>https://example.com/2</link>
                <pubDate>Mon, 01 Jun 2024 11:00:00 GMT</pubDate>
                <source>매일경제</source>
            </item>
        </channel></rss>"""

        mock_response = MagicMock()
        mock_response.content = rss_xml.encode("utf-8")
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.data_collection.news_sources import GoogleRSSSource

        source = GoogleRSSSource()
        articles = source.fetch("삼성전자 주가", "005930")

        assert isinstance(articles, list)
        assert len(articles) == 2
        assert articles[0]["source"] == "한국경제"
        assert "reliability_weight" in articles[0]
        assert "source_type" in articles[0]

    @patch("src.data_collection.news_sources.requests.get")
    def test_fetch_handles_error(self, mock_get):
        """GoogleRSSSource.fetch should return empty on error."""
        import requests as req
        mock_get.side_effect = req.RequestException("Connection error")

        from src.data_collection.news_sources import GoogleRSSSource

        source = GoogleRSSSource()
        articles = source.fetch("삼성전자 주가", "005930")

        assert articles == []


class TestNaverFinanceSectionSource:
    @patch("src.data_collection.news_sources.requests.get")
    def test_fetch_returns_articles(self, mock_get):
        """NaverFinanceSectionSource.fetch should parse table rows."""
        html = """
        <html><body>
        <table class="type5">
            <tr>
                <td class="title"><a href="/item/news_read.naver?article_id=123">삼성전자 분기 실적</a></td>
                <td class="date">2024.06.01</td>
            </tr>
            <tr>
                <td class="title"><a href="/item/news_read.naver?article_id=124">SK하이닉스 투자</a></td>
                <td class="date">2024.06.02</td>
            </tr>
        </table>
        </body></html>"""

        mock_response = MagicMock()
        mock_response.text = html
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.data_collection.news_sources import NaverFinanceSectionSource

        source = NaverFinanceSectionSource()
        articles = source.fetch("삼성전자 주가", "005930", pages=1)

        assert isinstance(articles, list)
        assert len(articles) >= 1
        assert articles[0]["source"] == "네이버금융"


class TestHankyungRSSSource:
    @patch("src.data_collection.news_sources.requests.get")
    def test_fetch_filters_by_keyword(self, mock_get):
        """HankyungRSSSource.fetch should only include articles matching keyword."""
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss><channel>
            <item>
                <title>삼성전자 반도체 호황</title>
                <link>https://hankyung.com/1</link>
                <pubDate>Mon, 01 Jun 2024 10:00:00 GMT</pubDate>
            </item>
            <item>
                <title>현대차 신차 출시</title>
                <link>https://hankyung.com/2</link>
                <pubDate>Mon, 01 Jun 2024 11:00:00 GMT</pubDate>
            </item>
        </channel></rss>"""

        mock_response = MagicMock()
        mock_response.content = rss_xml.encode("utf-8")
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        from src.data_collection.news_sources import HankyungRSSSource

        source = HankyungRSSSource()
        articles = source.fetch("삼성전자 주가", "005930")

        # Only "삼성전자" article should match
        assert len(articles) == 1
        assert "삼성전자" in articles[0]["title"]


class TestSourceRegistry:
    def test_get_enabled_sources(self):
        """get_enabled_sources should return sources for given names."""
        from src.data_collection.news_sources import get_enabled_sources

        sources = get_enabled_sources(["google_rss", "naver_finance_section"])
        assert len(sources) == 2
        assert sources[0].name == "google_rss"
        assert sources[1].name == "naver_finance_section"

    def test_get_enabled_sources_ignores_unknown(self):
        """Unknown source names should be silently skipped."""
        from src.data_collection.news_sources import get_enabled_sources

        sources = get_enabled_sources(["google_rss", "nonexistent_source"])
        assert len(sources) == 1


class TestNewsCrawlerDedup:
    def test_deduplication(self):
        """NewsCrawler._deduplicate should remove URL and title-prefix duplicates."""
        from src.data_collection.news_crawler import NewsCrawler

        articles = [
            {"title": "삼성전자 주가 상승세 지속 전망", "link": "https://example.com/1"},
            {"title": "삼성전자 주가 상승세 지속 전망 (종합)", "link": "https://example.com/2"},
            {"title": "삼성전자 주가 상승세 지속 전망", "link": "https://example.com/1"},  # URL dup
            {"title": "SK하이닉스 반도체 투자 확대", "link": "https://example.com/3"},
        ]

        unique = NewsCrawler._deduplicate(articles)
        assert len(unique) == 2  # title prefix dup + URL dup removed
