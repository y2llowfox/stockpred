"""네이버 금융 실시간 시세 크롤링."""

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_realtime_quote(ticker_code: str) -> dict:
    """네이버 금융에서 실시간/최근 시세를 크롤링한다.

    Returns
    -------
    dict with keys:
        price, change, change_pct, open, high, low, volume, prev_close
    """
    url = f"https://finance.naver.com/item/main.naver?code={ticker_code}"
    r = requests.get(url, headers=HEADERS, timeout=10)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    def _parse_int(text: str) -> int:
        return int(text.replace(",", "").replace("+", "").replace("-", "").strip())

    # 현재가
    price_tag = soup.select_one("p.no_today span.blind")
    price = _parse_int(price_tag.text) if price_tag else 0

    # 전일대비
    diff_tag = soup.select_one("p.no_exday em span.blind")
    change = 0
    if diff_tag:
        change = _parse_int(diff_tag.text)
        # 하락인지 확인
        em_tag = soup.select_one("p.no_exday em")
        if em_tag and "nv_down" in em_tag.get("class", []):
            change = -change

    # 시가/고가/저가/거래량 등 (no_info 테이블)
    info_values = soup.select("table.no_info tr td span.blind")
    prev_close = _parse_int(info_values[0].text) if len(info_values) > 0 else 0
    open_price = _parse_int(info_values[1].text) if len(info_values) > 1 else 0
    high = _parse_int(info_values[2].text) if len(info_values) > 2 else 0
    volume = _parse_int(info_values[4].text) if len(info_values) > 4 else 0
    low = _parse_int(info_values[5].text) if len(info_values) > 5 else 0

    change_pct = (change / prev_close * 100) if prev_close else 0.0

    return {
        "price": price,
        "change": change,
        "change_pct": round(change_pct, 2),
        "open": open_price,
        "high": high,
        "low": low,
        "volume": volume,
        "prev_close": prev_close,
    }


def fetch_all_quotes(tickers: dict) -> dict:
    """모든 종목의 실시간 시세를 가져온다.

    Parameters
    ----------
    tickers : dict  {name: code}

    Returns
    -------
    dict  {name: quote_dict}
    """
    result = {}
    for name, code in tickers.items():
        try:
            result[name] = fetch_realtime_quote(code)
        except Exception as e:
            print(f"  [WARN] {name} 시세 크롤링 실패: {e}")
            result[name] = None
    return result
