"""Lightweight 15-minute updater for candidates already being monitored."""
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from stocknote_technicals import download_and_calculate
from stocknote_liquidity import buy_liquidity_issue
from stocknote_market_status import load_market_restrictions, stock_code
from stocknote_tracking import filter_new_notifications, load_active, update_active

WEBHOOK = os.getenv("DISCORD_WEBHOOK", "").strip()
JST = ZoneInfo("Asia/Tokyo")
MA5_NOTICE_PATH = Path(os.getenv("STOCKNOTE_DATA_DIR", "data")) / "ma5_notice_state.json"
ENTRY_RULE_VERSION = 5


def is_market_session(now=None):
    now = now or datetime.now(JST)
    if now.weekday() >= 5:
        return False
    minute = now.hour * 60 + now.minute
    return 9 * 60 <= minute <= 11 * 60 + 30 or 12 * 60 + 30 <= minute <= 15 * 60 + 30


def _load_ma5_notice_state():
    try:
        with MA5_NOTICE_PATH.open(encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_ma5_notice_state(state):
    MA5_NOTICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MA5_NOTICE_PATH.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, MA5_NOTICE_PATH)


def ma5_buy_events(rows):
    """Return only never-notified latest-bar MA5 upward crosses."""
    state = _load_ma5_notice_state()
    restrictions = load_market_restrictions()
    events = []
    for row in rows:
        if row.get("entry_rule_version") != ENTRY_RULE_VERSION:
            continue
        signal = row.get("bb_buy_signal") if "bb_buy_signal" in row else row.get("ma5_cross_up")
        if not row.get("buy_eligible") or not signal or buy_liquidity_issue(row.get("average_turnover_20d")):
            continue
        code = str(row.get("code", "")).strip()
        bar_time = str(row.get("ma5_bar_time", "")).strip()
        if not code or stock_code(code) in restrictions or not bar_time or state.get(code) == bar_time:
            continue
        events.append({
            "code": code, "name": row.get("name") or code,
            "price": row.get("price"), "bar_time": bar_time,
        })
        state[code] = bar_time
    if events:
        _save_ma5_notice_state(state)
    return events


def notify(events):
    if not events:
        print("No important state changes; Discord notification skipped.")
        return
    lines = ["📌 **Stocknote 監視候補の状態変化**"]
    for event in events:
        price = event.get("price")
        price_text = f" / ¥{price:,.0f}" if isinstance(price, (int, float)) else ""
        lines.append(f"• **{event['code']} {event['name']}**: {event.get('from') or '未登録'} → {event['to']}{price_text}")
    text = "\n".join(lines)[:1950]
    print(text)
    if WEBHOOK:
        response = requests.post(WEBHOOK, json={"content": text}, timeout=20)
        response.raise_for_status()


def notify_ma5(events):
    if not events:
        print("No new MA5 upward crosses.")
        return
    lines = ["✅ **Stocknote 買い**"]
    for event in events:
        price = event.get("price")
        price_text = f" / ¥{price:,.0f}" if isinstance(price, (int, float)) else ""
        lines.append(f"• **買い {event['code']} {event['name']}**{price_text}")
    text = "\n".join(lines)[:1950]
    print(text)
    if WEBHOOK:
        response = requests.post(WEBHOOK, json={"content": text}, timeout=20)
        response.raise_for_status()


def main(force=False):
    if not force and not is_market_session():
        print("Outside Tokyo Stock Exchange session; update skipped.")
        return
    active = load_active()
    rows = []
    for item in active:
        # 旧条件の候補から買い通知を出さない。履歴自体は削除せず保存する。
        if item.get("entry_rule_version") != ENTRY_RULE_VERSION:
            continue
        try:
            result = download_and_calculate(item["code"], item.get("name"), intraday=False)
            if result:
                result["entry_rule_version"] = ENTRY_RULE_VERSION
                rows.append(result)
        except Exception as exc:
            print(f"WARN {item.get('code')}: {exc}")
    notify_ma5(ma5_buy_events(rows))
    events = update_active(rows)
    # 点数の上昇だけでは買い通知を出さない。条件悪化・監視終了のみ通知する。
    risk_events = [
        event for event in filter_new_notifications(events)
        if event.get("to") in {"条件悪化", "見送り", "監視終了"}
    ]
    notify(risk_events)
    print(f"Updated {len(rows)}/{len(active)} active candidates.")


if __name__ == "__main__":
    main(force=os.getenv("STOCKNOTE_FORCE_UPDATE") == "1")
