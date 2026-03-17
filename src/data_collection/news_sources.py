"""멀티소스 뉴스 크롤러 레지스트리 — Google RSS, 네이버 금융 섹션, 한경 RSS, 매경 RSS."""

import time
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ── 기본 소스 인터페이스 ─────────────────────────────────────

class NewsSource:
    """모든 뉴스 소스의 기본 클래스."""
    name: str = ""
    source_type: str = ""
    reliability_weight: float = 0.7

    def fetch(self, keyword: str, ticker_code: str, **kwargs) -> list[dict]:
        raise NotImplementedError


# ── Google RSS ────────────────────────────────────────────────

class GoogleRSSSource(NewsSource):
    name = "google_rss"
    source_type = "rss"
    reliability_weight = 0.7

    def fetch(self, keyword: str, ticker_code: str, max_results: int = 100, **kwargs) -> list[dict]:
        encoded = quote(keyword)
        url = f"https://news.google.com/rss/search?q={encoded}&hl=ko&gl=KR&ceid=KR:ko"
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  [WARN] Google RSS 실패: {e}")
            return []

        articles = []
        try:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:max_results]:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")
                source_el = item.find("source")

                title = title_el.text.strip() if title_el is not None and title_el.text else ""
                if " - " in title:
                    title = title.rsplit(" - ", 1)[0].strip()

                link = link_el.text.strip() if link_el is not None and link_el.text else ""

                date_str = ""
                if pub_el is not None and pub_el.text:
                    try:
                        dt = parsedate_to_datetime(pub_el.text)
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except Exception:
                        date_str = pub_el.text

                source = source_el.text.strip() if source_el is not None and source_el.text else ""

                if title:
                    articles.append({
                        "title": title,
                        "date": date_str,
                        "link": link,
                        "source": source or "Google",
                        "source_type": self.source_type,
                        "body_snippet": "",
                        "reliability_weight": self.reliability_weight,
                    })
        except ET.ParseError:
            pass

        return articles


# ── 네이버 금융 섹션 뉴스 ─────────────────────────────────────

class NaverFinanceSectionSource(NewsSource):
    name = "naver_finance_section"
    source_type = "scrape"
    reliability_weight = 0.9

    def fetch(self, keyword: str, ticker_code: str, pages: int = 5, **kwargs) -> list[dict]:
        base_url = "https://finance.naver.com/item/news_news.naver"
        articles = []

        for page in range(1, pages + 1):
            try:
                params = {"code": ticker_code, "page": page}
                r = requests.get(base_url, params=params, headers=HEADERS, timeout=10)
                r.raise_for_status()
                soup = BeautifulSoup(r.text, "html.parser")

                table = soup.select_one("table.type5")
                if table is None:
                    break

                for row in table.select("tr"):
                    title_tag = row.select_one("td.title a") or row.select_one("a")
                    date_tag = row.select_one("td.date")
                    if title_tag is None or date_tag is None:
                        continue

                    title = title_tag.get_text(strip=True)
                    if not title:
                        continue

                    link = title_tag.get("href", "")
                    if link and not link.startswith("http"):
                        link = "https://finance.naver.com" + link

                    articles.append({
                        "title": title,
                        "date": date_tag.get_text(strip=True),
                        "link": link,
                        "source": "네이버금융",
                        "source_type": self.source_type,
                        "body_snippet": "",
                        "reliability_weight": self.reliability_weight,
                    })

                if page < pages:
                    time.sleep(0.5)
            except requests.RequestException:
                break

        return articles


# ── 한경 RSS ──────────────────────────────────────────────────

class HankyungRSSSource(NewsSource):
    name = "hankyung_rss"
    source_type = "rss"
    reliability_weight = 1.0

    RSS_URL = "https://www.hankyung.com/feed/stock"

    def fetch(self, keyword: str, ticker_code: str, max_results: int = 50, **kwargs) -> list[dict]:
        try:
            r = requests.get(self.RSS_URL, headers=HEADERS, timeout=15)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  [WARN] 한경 RSS 실패: {e}")
            return []

        articles = []
        try:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:max_results]:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")

                title = title_el.text.strip() if title_el is not None and title_el.text else ""
                link = link_el.text.strip() if link_el is not None and link_el.text else ""

                date_str = ""
                if pub_el is not None and pub_el.text:
                    try:
                        dt = parsedate_to_datetime(pub_el.text)
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except Exception:
                        date_str = pub_el.text

                # 키워드 필터 — 종목명이 제목에 포함된 것만
                kw_lower = keyword.replace(" 주가", "").strip()
                if title and kw_lower in title:
                    articles.append({
                        "title": title,
                        "date": date_str,
                        "link": link,
                        "source": "한국경제",
                        "source_type": self.source_type,
                        "body_snippet": "",
                        "reliability_weight": self.reliability_weight,
                    })
        except ET.ParseError:
            pass

        return articles


# ── 매경 RSS ──────────────────────────────────────────────────

class MaeilRSSSource(NewsSource):
    name = "maeil_rss"
    source_type = "rss"
    reliability_weight = 1.0

    RSS_URL = "https://www.mk.co.kr/rss/30100041/"

    def fetch(self, keyword: str, ticker_code: str, max_results: int = 50, **kwargs) -> list[dict]:
        try:
            r = requests.get(self.RSS_URL, headers=HEADERS, timeout=15)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"  [WARN] 매경 RSS 실패: {e}")
            return []

        articles = []
        try:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:max_results]:
                title_el = item.find("title")
                link_el = item.find("link")
                pub_el = item.find("pubDate")

                title = title_el.text.strip() if title_el is not None and title_el.text else ""
                link = link_el.text.strip() if link_el is not None and link_el.text else ""

                date_str = ""
                if pub_el is not None and pub_el.text:
                    try:
                        dt = parsedate_to_datetime(pub_el.text)
                        date_str = dt.strftime("%Y-%m-%d %H:%M")
                    except Exception:
                        date_str = pub_el.text

                kw_lower = keyword.replace(" 주가", "").strip()
                if title and kw_lower in title:
                    articles.append({
                        "title": title,
                        "date": date_str,
                        "link": link,
                        "source": "매일경제",
                        "source_type": self.source_type,
                        "body_snippet": "",
                        "reliability_weight": self.reliability_weight,
                    })
        except ET.ParseError:
            pass

        return articles


# ── 소스 레지스트리 ───────────────────────────────────────────

SOURCE_REGISTRY: dict[str, NewsSource] = {
    "google_rss": GoogleRSSSource(),
    "naver_finance_section": NaverFinanceSectionSource(),
    "hankyung_rss": HankyungRSSSource(),
    "maeil_rss": MaeilRSSSource(),
}


def get_enabled_sources(enabled_names: list[str] | None = None) -> list[NewsSource]:
    """활성화된 소스 목록 반환."""
    if enabled_names is None:
        from config.settings import NEWS_SOURCES_ENABLED
        enabled_names = NEWS_SOURCES_ENABLED
    return [SOURCE_REGISTRY[n] for n in enabled_names if n in SOURCE_REGISTRY]
