"""멀티소스 뉴스 크롤러 — 레지스트리 기반 소스 순회 + 본문 추출."""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config.settings import (
    CACHE_DIR, NEWS_MAX_PAGES, TICKERS,
    NEWS_SOURCES_ENABLED, NEWS_BODY_FETCH_ENABLED,
)
from src.data_collection.news_sources import get_enabled_sources
from src.data_collection.body_fetcher import fetch_bodies_batch

# 종목코드 → 검색 키워드 매핑
_TICKER_KEYWORDS = {
    "005930": "삼성전자 주가",
    "000660": "SK하이닉스 주가",
    "035420": "NAVER 주가",
}


def _ticker_to_keyword(ticker_code: str) -> str:
    """종목코드를 뉴스 검색 키워드로 변환."""
    if ticker_code in _TICKER_KEYWORDS:
        return _TICKER_KEYWORDS[ticker_code]
    name = next((n for n, c in TICKERS.items() if c == ticker_code), ticker_code)
    return f"{name} 주가"


class NewsCrawler:
    """멀티소스 뉴스 크롤러 — 등록된 모든 소스를 순회하여 수집."""

    CACHE_TTL_HOURS = 6

    def _cache_path(self, ticker_code: str) -> Path:
        return CACHE_DIR / f"{ticker_code}_news.json"

    def _is_cache_valid(self, cache_file: Path) -> bool:
        if not cache_file.exists():
            return False
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        return datetime.now() - mtime < timedelta(hours=self.CACHE_TTL_HOURS)

    def _load_cache(self, cache_file: Path) -> list[dict]:
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save_cache(self, cache_file: Path, data: list[dict]) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _deduplicate(articles: list[dict]) -> list[dict]:
        """URL + 제목 prefix 기반 중복 제거."""
        seen_urls = set()
        seen_titles = set()
        unique = []
        for a in articles:
            url = a.get("link", "")
            title_prefix = a["title"][:50]
            if url and url in seen_urls:
                continue
            if title_prefix in seen_titles:
                continue
            if url:
                seen_urls.add(url)
            seen_titles.add(title_prefix)
            unique.append(a)
        return unique

    def crawl(self, ticker_code: str, pages: int = NEWS_MAX_PAGES) -> list[dict]:
        """등록된 모든 소스에서 뉴스 수집.

        Returns
        -------
        list[dict] : title, date, link, source, source_type, body_snippet, reliability_weight
        """
        cache_file = self._cache_path(ticker_code)
        if self._is_cache_valid(cache_file):
            return self._load_cache(cache_file)

        keyword = _ticker_to_keyword(ticker_code)
        sources = get_enabled_sources(NEWS_SOURCES_ENABLED)

        all_articles = []
        for src in sources:
            print(f"  [{src.name}] 크롤링: '{keyword}'")
            try:
                fetched = src.fetch(keyword=keyword, ticker_code=ticker_code, pages=min(pages, 5))
                print(f"    → {len(fetched)}건")
                all_articles.extend(fetched)
            except Exception as e:
                print(f"    → 실패: {e}")

        # 중복 제거
        unique = self._deduplicate(all_articles)

        # 날짜 역순 정렬
        unique.sort(key=lambda a: a.get("date", ""), reverse=True)
        print(f"  총 {len(unique)}건 수집 (중복 제거 후)")

        self._save_cache(cache_file, unique)
        return unique

    def crawl_with_bodies(self, ticker_code: str, pages: int = NEWS_MAX_PAGES) -> list[dict]:
        """뉴스 수집 + 본문 추출까지 수행.

        Returns
        -------
        list[dict] : crawl()과 동일 + body_snippet 채워짐
        """
        articles = self.crawl(ticker_code, pages)

        if NEWS_BODY_FETCH_ENABLED:
            print(f"  본문 추출 중 (최대 50건)...")
            articles = fetch_bodies_batch(articles)
            body_count = sum(1 for a in articles if a.get("body_snippet"))
            print(f"  본문 추출 완료: {body_count}건")
            # 본문 포함 결과를 캐시에 재저장
            cache_file = self._cache_path(ticker_code)
            self._save_cache(cache_file, articles)

        return articles


# 하위 호환: 기존 NaverNewsCrawler 이름도 유지
NaverNewsCrawler = NewsCrawler
