"""기사 본문 추출기 — 주요 도메인별 파서 + Rate limiting."""

import time
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from config.settings import NEWS_BODY_MAX_CHARS

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Rate limit 설정
_FETCH_DELAY = 2.0  # 초
_BATCH_MAX = 50


def _parse_naver(soup: BeautifulSoup) -> str:
    """네이버 뉴스 본문 추출."""
    article = soup.select_one("#dic_area") or soup.select_one("#articeBody") or soup.select_one(".article_body")
    if article:
        return article.get_text(strip=True)
    return ""


def _parse_hankyung(soup: BeautifulSoup) -> str:
    """한국경제 본문 추출."""
    article = soup.select_one(".article-body") or soup.select_one("#articletxt") or soup.select_one(".txt-area")
    if article:
        return article.get_text(strip=True)
    return ""


def _parse_mk(soup: BeautifulSoup) -> str:
    """매일경제 본문 추출."""
    article = soup.select_one("#article_body") or soup.select_one(".art_txt") or soup.select_one(".news_cnt_detail_wrap")
    if article:
        return article.get_text(strip=True)
    return ""


def _parse_generic(soup: BeautifulSoup) -> str:
    """범용 본문 추출 (article 태그 or 최대 p 텍스트)."""
    article = soup.find("article")
    if article:
        return article.get_text(strip=True)
    paragraphs = soup.find_all("p")
    if paragraphs:
        return " ".join(p.get_text(strip=True) for p in paragraphs[:10])
    return ""


# 도메인별 파서 매핑
_DOMAIN_PARSERS = {
    "naver.com": _parse_naver,
    "n.news.naver.com": _parse_naver,
    "finance.naver.com": _parse_naver,
    "hankyung.com": _parse_hankyung,
    "www.hankyung.com": _parse_hankyung,
    "mk.co.kr": _parse_mk,
    "www.mk.co.kr": _parse_mk,
}


def _get_parser(url: str):
    """URL에 맞는 파서 함수 반환."""
    domain = urlparse(url).netloc.lower()
    for key, parser in _DOMAIN_PARSERS.items():
        if key in domain:
            return parser
    return _parse_generic


def fetch_body(url: str, max_chars: int = NEWS_BODY_MAX_CHARS) -> str:
    """단일 기사 본문 추출. 실패 시 빈 문자열 반환."""
    if not url:
        return ""
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        parser = _get_parser(url)
        body = parser(soup)
        return body[:max_chars] if body else ""
    except Exception:
        return ""


def fetch_bodies_batch(
    articles: list[dict],
    max_chars: int = NEWS_BODY_MAX_CHARS,
    delay: float = _FETCH_DELAY,
    batch_max: int = _BATCH_MAX,
) -> list[dict]:
    """기사 목록에 본문을 추가. Rate limiting 적용.

    이미 body_snippet이 있는 기사는 건너뜀.
    최대 batch_max건만 처리.
    """
    count = 0
    for article in articles:
        if count >= batch_max:
            break
        if article.get("body_snippet"):
            continue
        url = article.get("link", "")
        if not url:
            continue

        body = fetch_body(url, max_chars)
        if body:
            article["body_snippet"] = body
            count += 1
            if count < batch_max:
                time.sleep(delay)

    return articles
