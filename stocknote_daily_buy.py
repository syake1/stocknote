"""Display the latest confirmed daily results from Stocknote's normal buy scan."""

from datetime import timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars
import numpy as np
import pandas as pd

from stocknote_tracking import load_daily_buy

TOKYO = ZoneInfo("Asia/Tokyo")


@lru_cache(maxsize=1)
def tokyo_exchange():
    return exchange_calendars.get_calendar("XTKS")


def latest_confirmed_session(now=None):
    time = pd.Timestamp.now(tz=TOKYO) if now is None else pd.Timestamp(now)
    time = time.tz_localize(TOKYO) if time.tzinfo is None else time.tz_convert(TOKYO)
    calendar = tokyo_exchange()
    day = time.tz_localize(None).normalize()
    session = calendar.date_to_session(day, direction="previous")
    if session == day and time < calendar.session_close(session) + timedelta(minutes=15):
        session = calendar.previous_session(session)
    return session.date().isoformat()


def last_price_session(history):
    """Use the last actual bar, without stepping back over a missing close."""
    if history is None or history.empty:
        return None
    frame = history
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy(deep=False)
        frame.columns = frame.columns.get_level_values(0)
    if "Close" not in frame or not frame.index.is_monotonic_increasing:
        return None
    close = pd.to_numeric(frame["Close"].iloc[-1], errors="coerce")
    if not np.isfinite(close) or close <= 0:
        return None
    day = pd.Timestamp(frame.index[-1])
    if pd.isna(day):
        return None
    if day.tzinfo is not None:
        day = day.tz_convert(TOKYO)
    return day.date().isoformat()


def render_daily_buy():
    import streamlit as st

    st.header("買い判定", anchor="daily-buy")
    session = latest_confirmed_session()
    snapshot = load_daily_buy()
    if snapshot.get("price_session") != session:
        st.info(f"{session} の確定足による買い判定を確認中です。")
        return

    rows = snapshot["rows"]
    checked = snapshot["checked"]
    target = snapshot["target"]
    if rows:
        st.dataframe(pd.DataFrame([
            {"判定": "買い", "コード": row["code"], "銘柄名": row["name"], "判定終値": row["price"]}
            for row in rows
        ]), hide_index=True, width="stretch")
    elif checked == target:
        st.write("買い 0銘柄")
    else:
        st.info("取得できた銘柄の中では買い判定がありません。")
    st.caption(f"株価基準日 {session} ｜ 確定足を確認 {checked}/{target} 銘柄")
