"""Confirmed daily Ichimoku and MACD events, separate from buy selection."""

import numpy as np
import pandas as pd

from stocknote_daily_buy import last_price_session, latest_confirmed_session
from stocknote_market_status import load_market_restrictions, stock_code
from stocknote_tracking import DATA_DIR, _load_daily_snapshot, _save_daily_snapshot


TREND_EVENTS_PATH = DATA_DIR / "daily_trend_events.json"
ROW_FIELDS = {"code", "name", "price", "ichimoku", "macd_event"}


def _ichimoku_state(close, high, low):
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    return (
        (tenkan > kijun)
        & (close > span_a) & (close > span_b)
        & (close > close.shift(26))
    )


def _macd_event(macd, signal):
    prev, last = macd.iloc[-2], macd.iloc[-1]
    if not (last > signal.iloc[-1] and last > 0 and last > prev):
        return ""
    golden_cross = prev <= signal.iloc[-2]
    if prev <= 0:
        return "GC・0ライン同日上抜け" if golden_cross else "GC後の0ライン上抜け"
    return "0ライン上でGC" if golden_cross else ""


def trend_event_snapshot(history, session):
    """Use the latest two bars to detect newly confirmed events, not ongoing states."""
    if last_price_session(history) != session or len(history) < 79:
        return None
    if isinstance(history.columns, pd.MultiIndex):
        history = history.copy(deep=False)
        history.columns = history.columns.get_level_values(0)
    if not {"Close", "High", "Low"}.issubset(history.columns):
        return None
    prices = history[["Close", "High", "Low"]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    valid &= prices["High"].ge(prices["Close"]) & prices["Close"].ge(prices["Low"])
    if not valid.iloc[-79:].all():
        return None
    # Older missing quotes must not change the bar offsets in the valid window.
    prices = prices.loc[valid]
    close, high, low = (prices[col] for col in ("Close", "High", "Low"))
    state = _ichimoku_state(close, high, low)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    return {
        "price": float(close.iloc[-1]),
        "ichimoku": bool(state.iloc[-1] and not state.iloc[-2]),
        "macd_event": _macd_event(macd, signal),
    }


def load_trend_events():
    return _load_daily_snapshot(TREND_EVENTS_PATH, ROW_FIELDS)


def save_trend_events(session, rows, checked, target):
    return _save_daily_snapshot(TREND_EVENTS_PATH, load_trend_events(), session, rows, checked, target)


def render_trend_event_candidates():
    import streamlit as st

    from stocknote_candidate_view import selected_candidate

    st.header("三役好転・MACD上昇", anchor="trend-events")
    session = latest_confirmed_session()
    snapshot = load_trend_events()
    if snapshot.get("price_session") != session:
        st.info(f"{session} の確定日足はまだ集計されていません。")
        return

    restrictions = load_market_restrictions()
    rows = [row for row in snapshot["rows"] if stock_code(row["code"]) not in restrictions]
    rows.sort(key=lambda row: (not (row["ichimoku"] and row["macd_event"]), row["code"]))
    st.caption(
        f"判定日 {session} ｜ 三役好転 {sum(bool(row['ichimoku']) for row in rows)}銘柄"
        f" ｜ MACD上昇 {sum(bool(row['macd_event']) for row in rows)}銘柄"
        f" ｜ 確認済み {snapshot['checked']}/{snapshot['target']}銘柄"
    )
    if not rows:
        st.info("確認できた銘柄に新たな成立はありません。")
        return
    event = st.dataframe(
        pd.DataFrame([{
            "コード": row["code"], "銘柄名": row["name"],
            "三役好転": "成立" if row["ichimoku"] else "",
            "MACD（12・26・9）": row["macd_event"],
            "判定終値": row["price"],
        } for row in rows]),
        hide_index=True, width="stretch", key=f"trend_event_stocks_{session}",
        on_select="rerun", selection_mode="single-cell",
    )
    selected = selected_candidate(rows, event.selection)
    if selected:
        from stocknote_candidate_chart import render_daily_chart

        render_daily_chart(selected, key="trend_event_selected_chart")
