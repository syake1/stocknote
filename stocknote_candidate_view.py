"""Readable price changes shared by both monitored-candidate tables."""
import math
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from stocknote_market_status import load_market_restrictions, stock_code
from stocknote_liquidity import buy_liquidity_issue


def _number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def price_change(first, current):
    """Compare the confirmed close with the first detection price."""
    first = _number(first)
    current = _number(current)
    if first is None or first <= 0 or current is None or current <= 0:
        return None, None
    difference = round(current - first, 6)
    return difference, difference / first * 100


def signed_change(value, percent=False):
    if value is None:
        return "—"
    rounded = round(value, 2)
    if rounded == 0:
        return "0.00%" if percent else "0円"
    if percent:
        return f"{rounded:+.2f}%"
    return f"{rounded:+,.2f}".rstrip("0").rstrip(".") + "円"


def change_label(reference, close):
    amount, percent = price_change(reference, close)
    if amount is None:
        return "—"
    return f"{signed_change(amount)} ({signed_change(percent, percent=True)})"


def candidate_code(code):
    code = str(code or "").strip().upper().removesuffix(".T")
    if not re.fullmatch(r"[0-9A-Z]{4}", code):
        return None
    return code


def candidate_day(candidate, today=None):
    """Count calendar days inclusively, starting with detection day as day 1."""
    jst = ZoneInfo("Asia/Tokyo")
    today = today or datetime.now(jst).date()
    try:
        detected = datetime.fromisoformat(candidate.get("first_seen_at", ""))
        if detected.tzinfo is not None:
            detected = detected.astimezone(jst)
        return max(0, (today - detected.date()).days) + 1
    except (TypeError, ValueError):
        elapsed = _number(candidate.get("elapsed_days"))
        return max(0, int(elapsed)) + 1 if elapsed is not None else None


def candidate_status(candidate):
    restriction = load_market_restrictions().get(stock_code(candidate.get("code")))
    if restriction:
        return f"買い対象外：{restriction}"
    if candidate.get("buy_eligible") and candidate.get("pullback_zone", True):
        issue = buy_liquidity_issue(candidate.get("average_turnover_20d"))
        if issue:
            return f"監視：{issue}"
    if "bb_buy_signal" in candidate:
        return "買い" if candidate.get("buy_eligible") and candidate["bb_buy_signal"] else "監視"
    # Legacy rows have no BB decision; do not promote them from MA5 alone.
    return "監視"


def visible_candidates(candidates):
    """Keep every valid symbol in the active-candidate store visible."""
    return [candidate for candidate in candidates if candidate_code(candidate.get("code"))]


def confirmed_closes(frame, codes, session):
    """Read only the unadjusted close of the exact requested Tokyo session."""
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return {}
    days = frame.index
    if days.tz is not None:
        days = days.tz_convert("Asia/Tokyo").tz_localize(None)
    bars = frame.loc[days.normalize() == pd.Timestamp(session)]
    if len(bars) != 1:
        return {}

    result = {}
    for code in codes:
        ticker = f"{code}.T"
        if isinstance(bars.columns, pd.MultiIndex):
            level = next((i for i in range(bars.columns.nlevels)
                          if ticker in bars.columns.get_level_values(i)), None)
            if level is None:
                continue
            values = bars.xs(ticker, level=level, axis=1)
        elif len(codes) == 1:
            values = bars
        else:
            continue
        if "Close" in values:
            close = _number(values["Close"].iloc[0])
            if close is not None and close > 0:
                result[code] = close
    return result


@st.cache_data(ttl=180, max_entries=32, show_spinner=False)
def load_candidate_closes(codes, session, previous_session):
    import yfinance as yf

    if not codes:
        return {}, {}
    try:
        frame = yf.download(
            [f"{code}.T" for code in codes], period="1mo",
            interval="1d", group_by="ticker", auto_adjust=False,
            progress=False, threads=4, timeout=5,
        )
    except Exception:
        return {}, {}
    return confirmed_closes(frame, codes, session), confirmed_closes(frame, codes, previous_session)


def candidate_row(candidate, *, close=None, session=None, previous_close=None):
    close = _number(close)
    if close is None or close <= 0 or not session:
        close = None
    return {
        "コード": candidate_code(candidate.get("code")),
        "銘柄名": candidate.get("name"),
        "状態": candidate_status(candidate),
        "確定終値（円）": close,
        "終値の日付": session if close is not None else None,
        "前日比": change_label(previous_close, close),
        "初回検出比": change_label(candidate.get("first_price"), close),
        "初回価格": candidate.get("first_price"),
        "初回検出日時": candidate.get("first_seen_at"),
        "監視状態の更新日時": candidate.get("updated_at"),
    }


def selected_candidate(candidates, selection):
    cells = selection.get("cells", [])
    rows = selection.get("rows", [])
    index = cells[0][0] if cells else rows[0] if rows else None
    if isinstance(index, int) and 0 <= index < len(candidates):
        return candidates[index]
    return None


def watchlist_closes(codes, session, previous_session):
    from stocknote_candidate_chart import load_daily_prices

    prices, previous_prices = load_candidate_closes(codes, session, previous_session)
    for code in codes:
        if code in prices and code in previous_prices:
            continue
        chart = load_daily_prices(code, session)
        if chart.empty:
            continue
        bars = chart.set_index("Date")
        if code not in prices:
            prices.update(confirmed_closes(bars, (code,), session))
        if code not in previous_prices:
            previous_prices.update(confirmed_closes(bars, (code,), previous_session))
    return prices, previous_prices


def render_candidate_table(candidates, key="candidate_table"):
    from stocknote_daily_buy import latest_confirmed_session, tokyo_exchange
    from stocknote_stock_table import render_stock_chart_table

    session = latest_confirmed_session()
    previous_session = tokyo_exchange().previous_session(pd.Timestamp(session)).date().isoformat()
    codes = tuple(sorted({code for candidate in candidates if (code := candidate_code(candidate.get("code")))}))
    prices, previous_prices = watchlist_closes(codes, session, previous_session)
    if missing := len(codes) - len(prices):
        st.info(f"{session}の終値が未取得の{missing}銘柄は、終値と騰落を空欄で表示します。")
    st.caption(f"東証の確定終値：{session} ｜ 前日比の基準日：{previous_session} ｜ 監視状態は保存時点の判定です。")
    rows = []
    for candidate in candidates:
        code = candidate_code(candidate.get("code"))
        rows.append(candidate_row(candidate, close=prices.get(code), session=session, previous_close=previous_prices.get(code)))
    render_stock_chart_table(
        pd.DataFrame(rows),
        key=key,
        column_config={
            "コード": st.column_config.TextColumn(width=70),
            "銘柄名": st.column_config.TextColumn(width=165),
            "状態": st.column_config.TextColumn(width=145),
            "確定終値（円）": st.column_config.NumberColumn(width=110),
            "終値の日付": st.column_config.TextColumn(width=105),
            "前日比": st.column_config.TextColumn(width=135),
            "初回検出比": st.column_config.TextColumn(width=135),
        },
    )
    return session, prices
