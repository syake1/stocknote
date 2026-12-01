"""Daily Japanese sector rotation analysis using representative liquid stocks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from yahoo_data import fetch_yahoo_history


SECTOR_BASKETS = {
    "半導体": ["8035.T", "6857.T", "6920.T", "4063.T", "7735.T"],
    "証券": ["8601.T", "8604.T", "8473.T", "8697.T"],
    "銀行": ["8306.T", "8316.T", "8411.T", "7182.T", "8308.T"],
    "商社": ["8001.T", "8002.T", "8031.T", "8053.T", "8058.T"],
    "自動車": ["7203.T", "7267.T", "7201.T", "7269.T", "7270.T"],
    "防衛・重工": ["7011.T", "7012.T", "7013.T", "6208.T"],
    "電線・データセンター": ["5801.T", "5802.T", "5803.T", "1942.T"],
    "資源・エネルギー": ["1605.T", "1662.T", "5020.T", "5019.T"],
    "不動産": ["8801.T", "8802.T", "8830.T", "3289.T"],
    "建設": ["1801.T", "1802.T", "1803.T", "1812.T", "1861.T"],
    "小売・内需": ["9983.T", "3382.T", "8267.T", "3099.T"],
    "通信": ["9432.T", "9433.T", "9434.T", "9984.T"],
    "医薬品": ["4502.T", "4503.T", "4519.T", "4568.T"],
}

STOCK_NAMES = {
    "8035": "東京エレクトロン", "6857": "アドバンテスト", "6920": "レーザーテック",
    "4063": "信越化学工業", "7735": "SCREEN HD", "8601": "大和証券G",
    "8604": "野村HD", "8473": "SBI HD", "8697": "日本取引所G",
    "8306": "三菱UFJ", "8316": "三井住友FG", "8411": "みずほFG", "7182": "ゆうちょ銀行",
    "8308": "りそなHD",
    "8001": "伊藤忠商事", "8002": "丸紅", "8031": "三井物産", "8053": "住友商事", "8058": "三菱商事",
    "7203": "トヨタ自動車", "7267": "ホンダ", "7201": "日産自動車", "7269": "スズキ", "7270": "SUBARU",
    "7011": "三菱重工業", "7012": "川崎重工業", "7013": "IHI", "6208": "石川製作所",
    "5801": "古河電気工業", "5802": "住友電気工業", "5803": "フジクラ", "1942": "関電工",
    "1605": "INPEX", "1662": "石油資源開発", "5020": "ENEOS HD", "5019": "出光興産",
    "8801": "三井不動産", "8802": "三菱地所", "8830": "住友不動産", "3289": "東急不動産HD",
    "1801": "大成建設", "1802": "大林組", "1803": "清水建設", "1812": "鹿島", "1861": "熊谷組",
    "9983": "ファーストリテイリング", "3382": "セブン＆アイ", "8267": "イオン", "3099": "三越伊勢丹HD",
    "9432": "NTT", "9433": "KDDI", "9434": "ソフトバンク", "9984": "ソフトバンクG",
    "4502": "武田薬品工業", "4503": "アステラス製薬", "4519": "中外製薬", "4568": "第一三共",
}

ROTATION_STAGE_PRIORITY = {
    "循環初動": 0,
    "循環買い": 1,
    "反発初動": 2,
    "上昇継続": 3,
    "様子見": 4,
    "上昇後・過熱": 5,
    "資金流出": 6,
}


def _one_day_acceleration(day1, day5):
    """Compare today's return with the prior four-day daily pace."""
    prior_four_day_pace = (float(day5) - float(day1)) / 4.0
    return float(day1) - prior_four_day_pace


def rotation_pullback_context(series):
    """Evaluate a lower-band rebound without requiring a same-day MA5 cross.

    BB uses 20 closing prices and population standard deviation. A recent
    close at or below -1 sigma is a setup, not a -2 sigma touch. Only the
    first two rising closes after that setup qualify. Thresholds are a new,
    unbacktested strategy, independent of the existing contrarian rule.
    """
    close = pd.to_numeric(series, errors="coerce").dropna()
    result = {"循環押し目買い": False, "循環買い理由": "長期足不足", "反発日数": 0}
    if len(close) < 205 or not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
        return result
    ma75, ma200 = close.rolling(75).mean(), close.rolling(200).mean()
    middle, deviation = close.rolling(20).mean(), close.rolling(20).std(ddof=0)
    z = (close - middle) / deviation.replace(0, np.nan)
    result.update({"BB位置σ": float(z.iloc[-1]),
                   "75日線上向き": bool(ma75.iloc[-1] >= ma75.iloc[-6]),
                   "200日線上向き": bool(ma200.iloc[-1] >= ma200.iloc[-6])})
    if not result["75日線上向き"] or not result["200日線上向き"]:
        result["循環買い理由"] = "75日線または200日線が下向き"
        return result
    if close.iloc[-1] < ma200.iloc[-1]:
        result["循環買い理由"] = "200日線より下"
        return result
    rebound_days = 0
    for offset in range(1, 4):
        if close.iloc[-offset] <= close.iloc[-offset - 1]:
            break
        rebound_days += 1
    result["反発日数"] = rebound_days
    if rebound_days not in (1, 2):
        result["循環買い理由"] = "反発初日または2日目待ち"
        return result
    # The lower-band setup must precede the rebound, not be fabricated by it.
    setup = z.iloc[max(0, len(z) - 6):len(z) - rebound_days]
    if not setup.le(-1.0).any():
        result["循環買い理由"] = "直近5営業日にBB下側接近なし"
        return result
    setup_date = str(setup[setup.le(-1.0)].index[-1])[:10]
    result.update({"循環押し目買い": True, "BB接近日": setup_date,
                   "循環買い理由": f"BB下側接近後の反発{rebound_days}日目・75日線と200日線維持"})
    return result


def classify_rotation(day1, day5, day20, breadth5, above_ma20, breadth1=None):
    """Classify whether a sector is receiving fresh rotation money."""
    acceleration = _one_day_acceleration(day1, day5)
    if day5 >= 6.0 or day20 >= 12.0 or (above_ma20 >= 80 and day5 >= 4.0):
        return "上昇後・過熱", "追わない"
    if (
        breadth1 is not None
        and day1 >= 0.15
        and breadth1 >= 50
        and acceleration >= 0.25
        and -3.5 <= day5 < 2.5
        and -12.0 <= day20 <= 6.0
        and above_ma20 <= 80
    ):
        return "循環初動", "先回り監視"
    if day1 > 0 and day5 >= 0.75 and breadth5 >= 60 and -3.0 <= day20 < 12.0:
        return "循環買い", "買い候補"
    if day5 >= 1.0 and day20 > 0 and breadth5 >= 60 and above_ma20 >= 60:
        return "上昇継続", "押し目待ち"
    if day5 > 0 and day20 < 0 and breadth5 >= 50:
        return "反発初動", "監視"
    if day5 <= -1.0 and breadth5 <= 40:
        return "資金流出", "見送り"
    return "様子見", "中立"


def rank_rotation_stocks(sector_rows, market_score=50.0, limit=10):
    """Rank leaders in early or confirmed rotation sectors."""
    ranked = []
    risk_off = float(market_score) <= 38.0
    for sector in sector_rows or []:
        sector_state = sector.get("判定")
        if sector_state not in {"循環初動", "循環買い"}:
            continue
        sector_return = float(sector.get("5日%", 0.0) or 0.0)
        sector_flow = float(sector.get("資金流入点", 0.0) or 0.0)
        for stock in sector.get("銘柄候補", []):
            day1 = float(stock.get("1日%", 0.0) or 0.0)
            day5 = float(stock.get("5日%", 0.0) or 0.0)
            day20 = float(stock.get("20日%", 0.0) or 0.0)
            above_ma20 = bool(stock.get("20日線上"))
            ma5_cross_up = bool(stock.get("5日線上抜け"))
            ma5_distance = float(stock.get("5日線乖離%", 0.0) or 0.0)
            acceleration = float(
                stock.get("1日加速pt", _one_day_acceleration(day1, day5)) or 0.0
            )
            overheated = bool(
                day1 > 4.0 or day5 >= 7.0 or day20 >= 15.0 or ma5_distance > 3.0
            )
            if overheated:
                continue
            rebound_buy = stock.get("循環押し目買い") is True
            if rebound_buy:
                # This independent entry does not wait for MA20/cloud recovery
                # or a new MA5 crossover after the first rebound session.
                if day1 <= 0:
                    continue
            elif sector_state == "循環初動":
                near_ma5 = -2.0 <= ma5_distance <= 2.0
                if day1 <= 0 or day5 < -3.5 or day5 >= 4.0 or day20 > 12.0 or not near_ma5:
                    continue
            else:
                if day5 <= 0 or not above_ma20 or day1 < -2.0 or day20 > 15.0:
                    continue
                if day5 < sector_return - 1.0:
                    continue
            score = (66.0 if sector_state == "循環初動" else 52.0)
            score += sector_flow * 3.0 + acceleration * 6.0 + day1 * 1.5
            score += 8.0 if ma5_cross_up else 0.0
            score += 6.0 if -0.8 <= ma5_distance <= 1.2 else 0.0
            score -= max(day5 - 4.0, 0.0) * 3.0
            if day20 > 10.0:
                score -= (day20 - 10.0) * 2.0
            if ma5_distance > 2.0:
                score -= (ma5_distance - 2.0) * 5.0
            if sector_state == "循環初動":
                early_stage = "初動確認" if ma5_cross_up else "上抜け前"
            else:
                early_stage = "循環確認"
            if risk_off:
                handling = "地合い逆風・監視優先"
            elif rebound_buy:
                handling = "循環押し目買い・反発" + str(stock["反発日数"]) + "日目"
            elif sector_state == "循環初動" and ma5_cross_up:
                handling = "循環初動・5日線上抜け"
            elif sector_state == "循環初動":
                handling = "先回り監視・5日線付近"
            elif ma5_cross_up:
                handling = "循環買い・5日線上抜け"
            else:
                handling = "循環上位・5日線待ち"
            ranked.append({
                "業種・テーマ": sector["業種・テーマ"],
                "業種判定": sector_state,
                "コード": stock["コード"],
                "銘柄名": stock["銘柄名"],
                "現在値": stock["現在値"],
                "1日%": day1,
                "5日%": day5,
                "20日%": day20,
                "循環点": float(np.clip(score, 0, 100)),
                "扱い": handling,
                "初動段階": early_stage,
                "過熱判定": "未過熱",
                "1日加速pt": acceleration,
                "5日線上抜け": ma5_cross_up,
                "5日線乖離%": ma5_distance,
                "循環押し目買い": bool(rebound_buy and not risk_off),
                "循環買い理由": stock.get("循環買い理由", "従来の5日線条件"),
                "反発日数": stock.get("反発日数", 0),
                "検証状態": "未検証" if rebound_buy else "従来ルール",
            })
    ranked.sort(key=lambda row: (
        0 if row["循環押し目買い"] else 1,
        0 if row["業種判定"] == "循環初動" else 1,
        0 if row["初動段階"] == "初動確認" else 1,
        -row["循環点"],
    ))
    return ranked[:limit]


def analyze_close_prices(close, baskets=None):
    """Return ranked sector rows from a ticker-by-column close-price frame."""
    baskets = baskets or SECTOR_BASKETS
    if close is None or close.empty:
        return [], None
    rows = []
    latest_dates = []
    latest_available = close.dropna(how="all").index.max()
    for sector, symbols in baskets.items():
        metrics = []
        for symbol in symbols:
            if symbol not in close.columns:
                continue
            series = pd.to_numeric(close[symbol], errors="coerce").dropna()
            if len(series) < 22:
                continue
            if series.index[-1] != latest_available:
                continue
            current = float(series.iloc[-1])
            previous = float(series.iloc[-2])
            ma5 = series.rolling(5).mean()
            ma5_cross_up = bool(
                previous <= float(ma5.iloc[-2])
                and current > float(ma5.iloc[-1])
            )
            code = symbol.removesuffix(".T")
            metrics.append({
                **rotation_pullback_context(series),
                "コード": code,
                "銘柄名": STOCK_NAMES.get(code, code),
                "現在値": current,
                "1日%": (current / float(series.iloc[-2]) - 1) * 100,
                "5日%": (current / float(series.iloc[-6]) - 1) * 100,
                "20日%": (current / float(series.iloc[-21]) - 1) * 100,
                "1日上昇": current > previous,
                "5日上昇": current > float(series.iloc[-6]),
                "20日線上": current >= float(series.tail(20).mean()),
                "5日線上": current >= float(ma5.iloc[-1]),
                "5日線上抜け": ma5_cross_up,
                "5日線乖離%": (current / float(ma5.iloc[-1]) - 1) * 100,
                "1日加速pt": _one_day_acceleration(
                    (current / float(series.iloc[-2]) - 1) * 100,
                    (current / float(series.iloc[-6]) - 1) * 100,
                ),
            })
            latest_dates.append(series.index[-1])
        if not metrics:
            continue
        frame = pd.DataFrame(metrics)
        day1 = float(frame["1日%"].mean())
        day5 = float(frame["5日%"].mean())
        day20 = float(frame["20日%"].mean())
        breadth1 = float(frame["1日上昇"].mean() * 100)
        breadth5 = float(frame["5日上昇"].mean() * 100)
        above_ma20 = float(frame["20日線上"].mean() * 100)
        acceleration = _one_day_acceleration(day1, day5)
        rotation, action = classify_rotation(
            day1, day5, day20, breadth5, above_ma20, breadth1
        )
        flow_score = (
            day1 * 0.25 + day5 * 0.45 + day20 * 0.20
            + (breadth1 - 50) * 0.04 + (breadth5 - 50) * 0.02
        )
        early_score = float(np.clip(
            50.0 + acceleration * 18.0 + (breadth1 - 50.0) * 0.25
            - max(day5 - 2.5, 0.0) * 5.0
            - max(day20 - 6.0, 0.0) * 2.0,
            0.0,
            100.0,
        ))
        rows.append({
            "業種・テーマ": sector,
            "判定": rotation,
            "売買目安": action,
            "1日%": day1,
            "5日%": day5,
            "20日%": day20,
            "1日上昇銘柄%": breadth1,
            "5日上昇銘柄%": breadth5,
            "20日線上銘柄%": above_ma20,
            "1日加速pt": acceleration,
            "初動点": early_score,
            "資金流入点": float(flow_score),
            "取得銘柄数": len(metrics),
            "銘柄候補": sorted(
                frame.to_dict("records"),
                key=lambda item: (
                    bool(item["5日線上抜け"]),
                    float(item["1日加速pt"]),
                    -abs(float(item["5日線乖離%"])) if "5日線乖離%" in item else 0.0,
                ),
                reverse=True,
            ),
        })
    rows.sort(key=lambda row: (
        ROTATION_STAGE_PRIORITY.get(row["判定"], 99),
        -row["初動点"],
        -row["資金流入点"],
    ))
    latest = max(latest_dates) if latest_dates else None
    return rows, latest


def download_sector_rotation():
    symbols = list(dict.fromkeys(symbol for values in SECTOR_BASKETS.values() for symbol in values))
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=430)
    series_by_symbol = {}

    def fetch_close(symbol):
        history = fetch_yahoo_history(symbol, start, end)
        series = pd.to_numeric(history["Close"], errors="coerce").dropna()
        now = datetime.now(ZoneInfo("Asia/Tokyo"))
        dates = pd.DatetimeIndex(series.index).date
        # Intraday jobs must not turn an unfinished daily candle into a buy.
        cutoff = now.date() if (now.hour, now.minute) >= (15, 40) else now.date() - timedelta(days=1)
        return series[dates <= cutoff]

    # A failed symbol must not hide the remaining sectors from the daily report.
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_close, symbol): symbol for symbol in symbols}
        for future in as_completed(futures):
            symbol = futures[future]
            try:
                series = future.result()
            except Exception:
                continue
            if not series.empty:
                series_by_symbol[symbol] = series

    if not series_by_symbol:
        return [], None
    close = pd.DataFrame(series_by_symbol).sort_index()
    return analyze_close_prices(close)
