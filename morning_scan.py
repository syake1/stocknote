"""Headless Stocknote morning scan for GitHub Actions.

Reads data/saved_universe.csv, evaluates daily technical conditions, and posts
ranked buy candidates to Discord when DISCORD_WEBHOOK is configured.
"""
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from monitor_candidates import notify
from stocknote_fundamentals import get_fundamentals
from stocknote_holding_analysis import market_score as current_market_score
from stocknote_short import (
    MIN_SHORT_MA75_DISTANCE_PCT,
    assess_short,
    short_technical_snapshot,
    short_watch_reason,
)
from stocknote_daily_buy import daily_pullback_snapshot, last_price_session, latest_confirmed_session
from stocknote_decline_counter import completed_daily_history
from stocknote_market_status import load_market_restrictions, refresh_market_restrictions, stock_code
from stocknote_trend_events import save_trend_events, trend_event_snapshot
from stocknote_tracking import filter_new_notifications, merge_new_candidates, save_daily_buy, save_daily_pullback
from stocknote_technicals import baseline_pullback_zone, daily_trend_context, rsi14, buy_review_context
from stocknote_liquidity import BUY_LIQUIDITY_MIN_LABEL, buy_liquidity_issue
from stocknote_sector_rotation import download_sector_rotation, rank_rotation_stocks
from stocknote_rotation_history import analyze_rotation_patterns, save_rotation_snapshot

UNIVERSE = os.getenv("STOCKNOTE_UNIVERSE", "data/saved_universe.csv")
WEBHOOK = os.getenv("DISCORD_WEBHOOK", "").strip()
SEND_MEETING = os.getenv("STOCKNOTE_SEND_MEETING", "0") == "1"
FORCE_MEETING = os.getenv("STOCKNOTE_FORCE_MEETING", "0") == "1"
MEETING_LABEL = os.getenv("STOCKNOTE_MEETING_LABEL", "朝の買い候補").strip() or "朝の買い候補"
JST = ZoneInfo("Asia/Tokyo")
MEETING_STATE_PATH = Path(os.getenv("STOCKNOTE_DATA_DIR", "data")) / "discord_meeting_state.json"
MEETING_PARTS = ("buy", "pullback", "rotation", "short")
TOP_N = int(os.getenv("STOCKNOTE_TOP_N", "5"))
MIN_SCORE = float(os.getenv("STOCKNOTE_MIN_BUY_SCORE", "0"))
ENTRY_RULE_VERSION = 5
MIN_FUNDAMENTAL_SCORE = float(os.getenv("STOCKNOTE_MIN_FUNDAMENTAL_SCORE", "40"))
SHORT_TOP_N = int(os.getenv("STOCKNOTE_SHORT_TOP_N", "5"))
SHORT_POOL = int(os.getenv("STOCKNOTE_SHORT_POOL", "12"))
DAILY_HISTORY_BATCH_SIZE = 50


def _meeting_key(label=MEETING_LABEL, now=None):
    value = now or datetime.now(JST)
    if value.tzinfo is None:
        value = value.replace(tzinfo=JST)
    else:
        value = value.astimezone(JST)
    return f"{value.date().isoformat()}|{label}"


def _load_meeting_state():
    try:
        with MEETING_STATE_PATH.open(encoding="utf-8") as fh:
            value = json.load(fh)
        return value if isinstance(value, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_meeting_state(state):
    MEETING_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MEETING_STATE_PATH.with_suffix(MEETING_STATE_PATH.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, MEETING_STATE_PATH)


def pending_meeting_parts(label=MEETING_LABEL, now=None, force=False):
    """Return report parts not yet delivered for this JST date and label."""
    if force:
        return list(MEETING_PARTS)
    delivered = _load_meeting_state().get(_meeting_key(label, now), {})
    if not isinstance(delivered, dict):
        delivered = {}
    return [part for part in MEETING_PARTS if not delivered.get(part)]


def mark_meeting_part_sent(part, label=MEETING_LABEL, now=None):
    if part not in MEETING_PARTS:
        raise ValueError(f"Unknown meeting part: {part}")
    value = now or datetime.now(JST)
    if value.tzinfo is None:
        value = value.replace(tzinfo=JST)
    else:
        value = value.astimezone(JST)
    state = _load_meeting_state()
    key = _meeting_key(label, value)
    delivered = state.get(key, {})
    if not isinstance(delivered, dict):
        delivered = {}
    delivered[part] = value.isoformat(timespec="seconds")
    state[key] = delivered
    cutoff = value.date().toordinal() - 35
    state = {
        state_key: sent
        for state_key, sent in state.items()
        if _state_key_is_recent(state_key, cutoff)
    }
    _save_meeting_state(state)


def _state_key_is_recent(key, cutoff):
    try:
        date_text = str(key).split("|", 1)[0]
        return datetime.fromisoformat(date_text).date().toordinal() >= cutoff
    except ValueError:
        return False


def normalize_code(value):
    text = str(value).strip().upper().replace(".T", "")
    text = re.sub(r"\.0$", "", text)
    m = re.search(r"([0-9A-Z]{4})", text)
    return m.group(1) if m else ""


def touched_ma75_recently(low, ma75, lookback=3):
    """Return True when price reached or broke the 75-day line recently."""
    aligned = pd.concat([low.rename("low"), ma75.rename("ma75")], axis=1).dropna().tail(lookback)
    return bool(not aligned.empty and (aligned["low"] <= aligned["ma75"]).any())


def touched_bb_lower_recently(low, lower, lookback=3):
    """Return True only when the daily low reached the lower Bollinger band."""
    aligned = pd.concat([low.rename("low"), lower.rename("lower")], axis=1).dropna().tail(lookback)
    return bool(not aligned.empty and (aligned["low"] <= aligned["lower"]).any())


def add_fundamental_judgement(row, fundamentals):
    """Keep contrarian timing primary, then use fundamentals as quality control."""
    result = dict(row)
    fundamental_score = float(fundamentals.get("score", 50.0))
    available = int(fundamentals.get("available", 0) or 0)
    if available and fundamental_score < MIN_FUNDAMENTAL_SCORE:
        return None
    technical_score = float(result["score"])
    result.update({
        "technical_score": technical_score,
        "fundamental_score": fundamental_score,
        "fundamental_comment": fundamentals.get("comment", "ファンダメンタル取得不可"),
        "fundamental_available": available,
        # The original Bollinger-band contrarian signal remains the main axis.
        "score": technical_score * 0.8 + fundamental_score * 0.2,
    })
    return result


def download_daily_history(code):
    return yf.download(
        f"{code}.T", period="14mo", interval="1d", auto_adjust=False,
        progress=False, threads=False,
    )


def iter_daily_histories(items):
    if len(items) < DAILY_HISTORY_BATCH_SIZE:
        for code, name in items:
            try:
                hist = download_daily_history(code)
            except Exception as exc:
                print(f"WARN {code}: {exc}", file=sys.stderr)
                hist = pd.DataFrame()
            yield code, name, hist
        return

    for start in range(0, len(items), DAILY_HISTORY_BATCH_SIZE):
        batch = items[start:start + DAILY_HISTORY_BATCH_SIZE]
        symbols = [f"{code}.T" for code, _ in batch]
        try:
            frames = yf.download(
                symbols, period="14mo", interval="1d", group_by="ticker",
                auto_adjust=False, progress=False, threads=8, timeout=12,
            )
        except Exception as exc:
            print(f"WARN daily history batch {start + 1}-{start + len(batch)}: {exc}", file=sys.stderr)
            frames = pd.DataFrame()
        if frames is None:
            frames = pd.DataFrame()
        ticker_level = None
        if isinstance(frames.columns, pd.MultiIndex):
            ticker_level = next((level for level in range(frames.columns.nlevels)
                                 if any(symbol in frames.columns.get_level_values(level) for symbol in symbols)), None)
        for (code, name), symbol in zip(batch, symbols):
            if ticker_level is not None and symbol in frames.columns.get_level_values(ticker_level):
                hist = frames.xs(symbol, axis=1, level=ticker_level).dropna(how="all")
            elif len(batch) == 1 and not isinstance(frames.columns, pd.MultiIndex):
                hist = frames.dropna(how="all")
            else:
                hist = pd.DataFrame()
            yield code, name, hist


def score_one(code, name, hist=None, *, watch_rows=None):
    h = hist if hist is not None else download_daily_history(code)
    if isinstance(h.columns, pd.MultiIndex):
        h.columns = h.columns.get_level_values(0)
    if h.empty or "Close" not in h or len(h) < 205:
        return None
    close = pd.to_numeric(h["Close"], errors="coerce").dropna()
    if len(close) < 205:
        return None
    rsi = rsi14(close)
    ma25 = close.rolling(25).mean()
    ma75 = close.rolling(75).mean()
    ma200 = close.rolling(200).mean()
    trend = daily_trend_context(h)
    if not trend:
        return None
    if not trend["buy_eligible"] and (
        watch_rows is None or trend["cloud_position"] != "雲の中"
    ):
        return None
    # Daily trend filter: compare with five trading days ago.
    ma75_now, ma75_prev = ma75.iloc[-1], ma75.iloc[-6]
    ma200_now, ma200_prev = ma200.iloc[-1], ma200.iloc[-6]
    if any(pd.isna(x) for x in (ma75_now, ma75_prev, ma200_now, ma200_prev)):
        return None
    if float(ma75_now) < float(ma75_prev) or float(ma200_now) < float(ma200_prev):
        return None
    std25 = close.rolling(25).std()
    lower = ma25 - 2 * std25
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    px, rv = float(close.iloc[-1]), float(rsi.iloc[-1])
    prev_px, prev_rsi = float(close.iloc[-2]), float(rsi.iloc[-2])
    m25, m75 = float(ma25.iloc[-1]), float(ma75.iloc[-1])
    m200 = float(ma200.iloc[-1])
    blo = float(lower.iloc[-1])
    std_now = float(std25.iloc[-1])
    bb_position = (px - m25) / max(std_now, 1e-9)
    md, sg = float(macd.iloc[-1]), float(signal.iloc[-1])
    vr = 1.0
    if "Volume" in h:
        v = pd.to_numeric(h["Volume"], errors="coerce").dropna()
        if len(v) >= 21 and float(v.iloc[-21:-1].mean()) > 0:
            vr = float(v.iloc[-1] / v.iloc[-21:-1].mean())
    reversal = False
    lower_wick_reversal = False
    low = pd.to_numeric(h["Low"], errors="coerce") if "Low" in h else None
    if "Open" in h and len(h) >= 2:
        o = pd.to_numeric(h["Open"], errors="coerce")
        if pd.notna(o.iloc[-1]) and pd.notna(o.iloc[-2]):
            reversal = bool(close.iloc[-2] < o.iloc[-2] and close.iloc[-1] > o.iloc[-1]
                            and close.iloc[-1] >= o.iloc[-2] and o.iloc[-1] <= close.iloc[-2])
        if low is not None and pd.notna(low.iloc[-1]) and pd.notna(o.iloc[-1]):
            body_bottom = min(float(o.iloc[-1]), px)
            body = abs(px - float(o.iloc[-1]))
            lower_wick = body_bottom - float(low.iloc[-1])
            lower_wick_reversal = bool(px >= float(o.iloc[-1]) and lower_wick >= max(body, px * 0.005))

    # ボリンジャーバンド逆張りを主軸にする。75日線まで下げていない
    # 高値圏銘柄は、RSIや25日線だけが条件を満たしても候補にしない。
    ma75_touched = bool(low is not None and touched_ma75_recently(low, ma75, lookback=3))
    bb_lower_touched = bool(low is not None and touched_bb_lower_recently(low, lower, lookback=3))
    ma75_distance_pct = (px / m75 - 1.0) * 100.0
    pullback_zone = baseline_pullback_zone(
        rv,
        px,
        m25,
        bb_position,
        ma75_touched,
        m75,
        bb_lower_touched=bb_lower_touched,
    )
    rebound_confirmed = bool(
        reversal or lower_wick_reversal
        or (px > prev_px and rv > prev_rsi)
    )
    review = buy_review_context(h)
    liquidity_issue = buy_liquidity_issue(review["average_turnover_20d"])
    if (
        watch_rows is not None
        and std_now > 0
        and px >= m200
        and bb_position < 0
        and low is not None
        and pd.notna(low.iloc[-1])
    ):
        pending = []
        if not bb_lower_touched:
            pending.append("−2σ未到達")
        if not rebound_confirmed:
            pending.append("反発待ち")
        if rv > 45:
            pending.append("RSIが45超")
        if bb_position > -0.5:
            pending.append("下げ幅不足")
        if not trend["buy_eligible"]:
            pending.append("雲上への回復待ち")
        if liquidity_issue:
            pending.append(liquidity_issue)
        watch_rows.append({
            "code": code, "name": name or code, "price": px, "rsi": rv,
            "bb_position": bb_position, "bb_lower": blo,
            "bar_date": close.index[-1].strftime("%m/%d"),
            "pending": pending,
        })
    if liquidity_issue or not trend["buy_eligible"] or not pullback_zone or not rebound_confirmed:
        return None

    buy_rsi = float(np.clip((45-rv)/17*35, 0, 35))
    buy_bb = 25.0 if px <= blo*1.02 else float(np.clip((m25-px)/max(m25-blo,1e-9)*20,0,20))
    buy_trend = (12.0 if m25 >= m75 else 4.0) + (5.0 if px >= m200 else 0.0)
    buy_macd = 8.0 if md >= sg else 2.0
    buy_volume = float(np.clip((vr-0.8)*6,0,8))
    buy_candle = 12.0 if reversal else 0.0
    ichimoku = 8.0 if trend["tenkan_cross_up"] else 5.0 if trend["tenkan_above_kijun"] else 0.0
    score = float(np.clip(buy_rsi+buy_bb+buy_trend+buy_macd+buy_volume+buy_candle+ichimoku,0,100))
    return {"code":code,"name":name or code,"price":px,"rsi":rv,"vr":vr,"score":score,
            "reversal":reversal,"lower_wick_reversal":lower_wick_reversal,
            "pullback_zone":pullback_zone,"rebound_confirmed":rebound_confirmed,
            "bb_position":bb_position,"ma75_touched":ma75_touched,
            "entry_rule_version": ENTRY_RULE_VERSION,
            "bb_buy_signal": True,
            "bb_lower_touched":bb_lower_touched,
            "ma75_distance_pct":ma75_distance_pct,
            "ma75_slope":"flat_or_up","ma200_slope":"flat_or_up", **trend,
            **review}


def build_discord_message(rows, total, meeting_label=MEETING_LABEL, now=None):
    """Build a distinct morning/night message, including zero-result reports."""
    rows = [row for row in rows if not buy_liquidity_issue(row.get("average_turnover_20d"))]
    now = now or datetime.now().strftime("%Y/%m/%d %H:%M")
    session = "夜" if "夜" in meeting_label else "朝"
    heading = f"📊 **Stocknote 買い（{session}）**  {now}"
    if rows:
        lines = [heading, f"買い：{len(rows)}銘柄（{BUY_LIQUIDITY_MIN_LABEL}）"]
        for i, r in enumerate(rows, 1):
            lines.append(f"{i}. **買い {r['code']} {r['name']}** / 判定時株価 ¥{r['price']:,.0f}")
            if r.get("buy_reason"):
                lines.append(f"  根拠：{r['buy_reason']}")
            if r.get("recent_low") is not None:
                lines.append(f"  直近5日安値 ¥{r['recent_low']:,.1f} / 終値から {r['recent_low_distance_pct']:.1f}%下")
            if r.get("liquidity_note"):
                lines.append(f"  流動性：{r['liquidity_note']}")
            if r.get("fundamental_available") == 0:
                lines.append("  業績・財務データ未確認")
    else:
        lines = [heading, "買いなし（条件に合う銘柄はありません）"]
    return "\n".join(lines)


def build_pullback_watch_message(rows, candidates, total):
    buy_codes = {row["code"] for row in candidates}
    eligible = [row for row in rows if row["code"] not in buy_codes]
    eligible.sort(key=lambda row: (abs(row["bb_position"] + 2), row["code"]))
    lines = [
        "🔎 **Stocknote 押し目監視（買いサインではありません）**",
        f"登録CSV {total}銘柄 / 買い候補 {len(candidates)}銘柄 / 押し目監視 {len(eligible)}銘柄",
    ]
    for row in eligible[:5]:
        pending = "・".join(row["pending"]) or "ファンダ・順位など最終条件を確認"
        lines.append(
            f"**{row['code']} {row['name']}** / {row['bar_date']} 日足値 ¥{row['price']:,.0f}"
            f" / −2σ ¥{row['bb_lower']:,.0f} / BB {row['bb_position']:.2f}σ"
            f" / RSI {row['rsi']:.1f} / {pending}"
        )
    if not eligible:
        lines.append("表示条件を満たす監視銘柄はありません。")
    return "\n".join(lines)


def post_discord(rows, total):
    text = build_discord_message(rows, total)
    print(text)
    if not WEBHOOK:
        print("DISCORD_WEBHOOK is not configured; skipping Discord post.")
        return False
    resp = requests.post(WEBHOOK, json={"content": text[:1950]}, timeout=20)
    resp.raise_for_status()
    return True


def post_discord_text(text):
    print(text)
    if not WEBHOOK:
        print("DISCORD_WEBHOOK is not configured; skipping Discord post.")
        return False
    resp = requests.post(WEBHOOK, json={"content": text[:1950]}, timeout=20)
    resp.raise_for_status()
    return True


def build_rotation_discord_message(sector_rows, candidates, now=None):
    """Always show sector rotation, even when no sector has reached buy status."""
    now = now or datetime.now().strftime("%Y/%m/%d %H:%M")
    actionable = [
        row for row in sector_rows or []
        if row.get("判定") in {"循環初動", "循環買い"}
    ]
    displayed = (actionable or list(sector_rows or []))[:3]
    lines = [f"🔁 **Stocknote 本日の循環セクター**  {now}"]
    if not displayed:
        lines.append("セクターデータを取得できませんでした。次回の定時処理で再確認します。")
        return "\n".join(lines)
    if not actionable:
        lines.append("循環初動・循環買いは0業種です。資金流入点の上位を監視表示します。")
    for rank, row in enumerate(displayed, 1):
        lines.append(
            f"{rank}. **{row['業種・テーマ']}**  {row.get('判定', '様子見')}"
            f" / 1日 {float(row.get('1日%', 0)):+.2f}%"
            f" / 5日 {float(row.get('5日%', 0)):+.2f}%"
            f" / 初動 {float(row.get('初動点', 0)):.0f}点"
        )
    if candidates:
        lines.append("**セクター内の買い検討・監視銘柄**")
        for rank, row in enumerate(candidates[:5], 1):
            lines.append(
                f"{rank}. **{row['コード']} {row['銘柄名']}**"
                f" / {row['業種・テーマ']} / {row.get('扱い', '監視')}"
                f" / 1日 {float(row.get('1日%', 0)):+.2f}%"
            )
    else:
        lines.append("セクター内の個別銘柄は5日線条件待ちです。")
    lines.append("上昇後のセクターは追わず、初動と5日線付近を優先します。")
    return "\n".join(lines)


def build_short_discord_message(rows, total, now=None):
    """Report MA75-overextended short watches and their execution status."""
    now = now or datetime.now().strftime("%Y/%m/%d %H:%M")
    lines = [f"📉 **Stocknote 75日線上方乖離・信用売り監視**  {now}"]
    if not rows:
        lines.append(
            f"母集団 {total}銘柄 / 本日は75日線より"
            f"+{MIN_SHORT_MA75_DISTANCE_PCT:.1f}%以上乖離した監視銘柄なし"
        )
        return "\n".join(lines)
    lines.append(f"母集団 {total}銘柄 / 上位 {min(len(rows), SHORT_TOP_N)}銘柄")
    for rank, row in enumerate(rows[:SHORT_TOP_N], 1):
        lines.append(
            f"{rank}. **{row['コード']} {row['銘柄名']}**"
            f" / {row.get('空売り区分', '監視')} / 総合 {float(row.get('空売り総合評価', 0)):.1f}"
            f" / RSI {float(row.get('RSI14', 0)):.1f}"
            f" / 75日線乖離 {float(row.get('75日線乖離%', 0)):+.1f}%"
            f" / 反落確認 {'済' if row.get('空売り反落確認') else '待ち'}"
            f" / 出来高 {float(row.get('出来高倍率', 1)):.1f}倍"
            f" / {row.get('空売り監視理由', '下落条件を監視')}"
        )
    if any(row.get("貸借確認") is not True for row in rows[:SHORT_TOP_N]):
        lines.append("SBIの売建可否を未確認の銘柄は監視のみです。貸株料・逆日歩・決算日も確認してください。")
    lines.append("75日線上方乖離が必須です。反落確認前は監視のみで、信用売りの自動発注は行いません。")
    return "\n".join(lines)


def update_rotation_ranking(market_score=50.0):
    """Save sector history and return the rows used by the daily report."""
    sector_rows, sector_date = download_sector_rotation()
    candidates = rank_rotation_stocks(sector_rows, market_score=market_score)
    asof = str(sector_date)[:10] if sector_date is not None else datetime.now().strftime("%Y-%m-%d")
    history = save_rotation_snapshot(candidates, asof)
    patterns = analyze_rotation_patterns(candidates, history, market_score=market_score, asof=asof)
    early = [row for row in patterns if row["初動加速"]]
    print(
        f"rotation reference: {len(candidates)} leaders / {len(early)} early accelerations; "
        "included in the daily sector report"
    )
    return sector_rows, patterns


def select_buy_candidates(results, fundamentals_by_code):
    ranked = sorted(
        (row for row in results if not buy_liquidity_issue(row.get("average_turnover_20d"))),
        key=lambda row: row["score"], reverse=True,
    )
    judged = []
    for row in ranked:
        code = row["code"]
        if code not in fundamentals_by_code:
            try:
                fundamentals_by_code[code] = get_fundamentals(code)
            except Exception as exc:
                print(f"WARN fundamentals {code}: {exc}", file=sys.stderr)
                fundamentals_by_code[code] = {"score": 50.0, "available": 0, "comment": "ファンダメンタル取得不可"}
        enriched = add_fundamental_judgement(row, fundamentals_by_code[code])
        if enriched and enriched["score"] >= MIN_SCORE:
            judged.append(enriched)
    judged.sort(key=lambda row: row["score"], reverse=True)
    return judged[:TOP_N]


def main(*, buy_display_only=False):
    if not os.path.exists(UNIVERSE):
        raise SystemExit(f"Saved universe not found: {UNIVERSE}. Register CSV in Stocknote first.")
    df = pd.read_csv(UNIVERSE, dtype=str, encoding="utf-8-sig")
    code_col = "コード" if "コード" in df.columns else df.columns[0]
    name_col = "銘柄名" if "銘柄名" in df.columns else None
    items=[]
    for _, row in df.iterrows():
        code=normalize_code(row.get(code_col,""))
        if code:
            items.append((code, str(row.get(name_col, code)) if name_col else code))
    universe_by_code = {}
    for _, row in df.iterrows():
        code = normalize_code(row.get(code_col, ""))
        if code:
            universe_by_code[code] = row.to_dict()
    now = datetime.now(JST)
    expected_session = latest_confirmed_session(now)
    restrictions = load_market_restrictions() if buy_display_only else refresh_market_restrictions()
    results = []
    daily_results = []
    daily_checked = 0
    pullback_rows = []
    pullback_checked = 0
    trend_rows = []
    trend_checked = 0
    watch_rows = []
    short_technical = []
    for i, (code, name, hist) in enumerate(iter_daily_histories(items), 1):
        if i % 25 == 0:
            print(f"scanning {i}/{len(items)}", flush=True)
        try:
            buy_blocked = stock_code(code) in restrictions
            if buy_display_only:
                hist = completed_daily_history(hist, now=now)
                if last_price_session(hist) != expected_session:
                    continue
            confirmed = None
            try:
                confirmed = hist if buy_display_only else completed_daily_history(hist, now=now)
                pullback = daily_pullback_snapshot(confirmed, expected_session)
                if pullback is not None:
                    pullback_checked += 1
                    if pullback.pop("matches") and not buy_blocked:
                        pullback_rows.append(dict(pullback, code=code, name=name or code))
            except Exception as exc:
                print(f"WARN pullback {code}: {exc}", file=sys.stderr)
            if not buy_blocked:
                try:
                    trend_event = trend_event_snapshot(confirmed, expected_session)
                    if trend_event is not None:
                        trend_checked += 1
                        if trend_event["ichimoku"] or trend_event["macd_event"]:
                            trend_rows.append(dict(trend_event, code=code, name=name or code))
                except Exception as exc:
                    print(f"WARN trend event {code}: {exc}", file=sys.stderr)
            session = last_price_session(hist)
            r = None if buy_blocked else score_one(
                code, name, hist=hist, watch_rows=watch_rows if SEND_MEETING and not buy_display_only else None,
            )
            if r:
                results.append(r)
            if session == expected_session:
                daily_checked += 1
                if r:
                    daily_results.append(r)
            if buy_display_only:
                continue
            short_row = short_technical_snapshot(code, name, hist)
            if short_row:
                reason = short_watch_reason(short_row)
                if reason:
                    short_row["空売り監視理由"] = reason
                    short_technical.append(short_row)
        except Exception as exc:
            print(f"WARN {code}: {exc}", file=sys.stderr)
    if pullback_checked and save_daily_pullback(expected_session, pullback_rows, pullback_checked, len(items)):
        print(f"Daily pullback: {expected_session} / {len(pullback_rows)} candidates / {pullback_checked}/{len(items)} checked")
    if trend_checked and save_trend_events(expected_session, trend_rows, trend_checked, len(items)):
        print(f"Daily trend events: {expected_session} / {len(trend_rows)} signals / {trend_checked}/{len(items)} checked")
    fundamentals_by_code = {}
    candidates = select_buy_candidates(results, fundamentals_by_code)
    if daily_checked:
        daily_buys = (candidates if len(daily_results) == len(results)
                      else select_buy_candidates(daily_results, fundamentals_by_code))
        if save_daily_buy(expected_session, daily_buys, daily_checked, len(items)):
            print(f"Daily buy view: {expected_session} / {len(daily_buys)} buys / {daily_checked}/{len(items)} checked")
    if buy_display_only:
        if not daily_checked:
            raise SystemExit(f"No confirmed prices for {expected_session}")
        return
    events = merge_new_candidates(candidates)
    print(f"buy scan: {len(results)} technical matches / {len(candidates)} selected / {len(events)} newly saved")
    try:
        market_score = current_market_score()
    except Exception as exc:
        print(f"WARN market score: {exc}", file=sys.stderr)
        market_score = 50.0
    short_technical.sort(
        key=lambda row: (
            bool(row.get("空売り反落確認")),
            bool(row.get("空売りトレンド適合")),
            float(row.get("空売りスコア") or 0.0),
        ),
        reverse=True,
    )
    short_rows = []
    for row in short_technical[:SHORT_POOL]:
        try:
            fundamentals = get_fundamentals(row["コード"])
        except Exception as exc:
            print(f"WARN short fundamentals {row['コード']}: {exc}", file=sys.stderr)
            fundamentals = {}
        row.update(assess_short(
            row,
            fundamentals,
            universe_by_code.get(row["コード"], {}),
            market_score,
        ))
        if row["空売り状態"] in {"空売り条件到達", "空売り条件接近"}:
            row["空売り区分"] = "実行候補"
        elif row["空売り状態"] == "反落確認待ち":
            row["空売り区分"] = "乖離監視"
        elif row.get("75日線上方乖離条件"):
            row["空売り区分"] = "本命監視"
        else:
            row["空売り区分"] = "早期監視"
        short_rows.append(row)
    short_rows.sort(
        key=lambda row: (
            row.get("空売り区分") == "実行候補",
            row.get("空売り区分") == "本命監視",
            row.get("空売り区分") == "乖離監視",
            float(row.get("空売り総合評価") or 0.0),
        ),
        reverse=True,
    )
    try:
        sector_rows, rotation_patterns = update_rotation_ranking(market_score)
    except Exception as exc:
        print(f"WARN rotation ranking: {exc}", file=sys.stderr)
        sector_rows, rotation_patterns = [], []
    if SEND_MEETING:
        pending = pending_meeting_parts(force=FORCE_MEETING)
        reports = {
            "buy": lambda: post_discord(candidates, len(items)),
            "pullback": lambda: post_discord_text(
                build_pullback_watch_message(watch_rows, candidates, len(items))
            ),
            "rotation": lambda: post_discord_text(
                build_rotation_discord_message(sector_rows, rotation_patterns)
            ),
            "short": lambda: post_discord_text(
                build_short_discord_message(short_rows, len(items))
            ),
        }
        if not pending:
            print(f"{MEETING_LABEL} was already delivered today; Discord backup skipped.")
        for part in pending:
            if reports[part]():
                mark_meeting_part_sent(part)
    notify(filter_new_notifications(events))
    print(
        f"new scan: {len(candidates)} buy candidates / {len(short_rows)} short watches "
        f"/ {len(rotation_patterns)} sector leaders from {len(items)} stocks"
    )


if __name__ == "__main__":
    main(buy_display_only="--buy-display-only" in sys.argv[1:])

