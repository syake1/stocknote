"""Current JPX supervision and delisting designations for live buy screening."""

import json
import os
import re
from pathlib import Path
from unicodedata import normalize

import requests
from bs4 import BeautifulSoup


JPX_STATUS_URL = "https://www.jpx.co.jp/listing/market-alerts/supervision/index.html"
STATUS_PATH = Path(os.getenv("STOCKNOTE_DATA_DIR", "data")) / "jpx_market_restrictions.json"
STATUSES = ("監理銘柄（確認中）", "監理銘柄（審査中）", "整理銘柄")


def stock_code(value):
    return normalize("NFKC", "" if value is None else str(value)).strip().upper().removesuffix(".T").removesuffix(".0")


def parse_market_restrictions(html):
    soup = BeautifulSoup(html, "html.parser")
    codes = {}
    seen = set()
    section = None
    for node in soup.find_all(["h2", "h3", "table"]):
        if node.name != "table":
            title = node.get_text(strip=True)
            section = title if title in STATUSES else None
            continue
        if section is None:
            continue
        header = node.find("tr")
        fields = [cell.get_text(strip=True) for cell in header.find_all("th")] if header else []
        if "コード" not in fields or "指定年月日" not in fields:
            continue
        index = fields.index("コード")
        seen.add(section)
        for tr in node.find_all("tr")[1:]:
            cells = tr.find_all("td")
            if not cells:
                continue
            if len(cells) == 1 and any(marker in cells[0].get_text(strip=True) for marker in ("ありません", "該当なし")):
                continue
            code = stock_code(cells[index].get_text(strip=True)) if len(cells) > index else ""
            if not re.fullmatch(r"[0-9A-Z]{4}", code):
                raise ValueError("Unexpected code in JPX designation table")
            codes[code] = section
        section = None
    if seen != set(STATUSES):
        raise ValueError("JPX designation tables are incomplete")
    return codes


def load_market_restrictions():
    with STATUS_PATH.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or any(
        not re.fullmatch(r"[0-9A-Z]{4}", code) or status not in STATUSES
        for code, status in data.items()
    ):
        raise ValueError("Invalid JPX designation cache")
    return data


def save_market_restrictions(codes):
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(codes, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, STATUS_PATH)


def refresh_market_restrictions():
    try:
        response = requests.get(JPX_STATUS_URL, timeout=10)
        response.raise_for_status()
        codes = parse_market_restrictions(response.content)
    except (requests.RequestException, ValueError) as exc:
        print(f"WARN JPX designation update: {exc}; using saved list")
        return load_market_restrictions()
    try:
        previous = load_market_restrictions()
    except (OSError, ValueError):
        previous = None
    if codes != previous:
        save_market_restrictions(codes)
    return codes
