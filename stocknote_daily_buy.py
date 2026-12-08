"""Display the latest confirmed daily results from Stocknote's normal buy scan."""

from datetime import timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars
import numpy as np
import pandas as pd

from stocknote_market_status import load_market_restrictions, stock_code
from stocknote_tracking import load_daily_buy, load_daily_pullback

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


def daily_pullback_snapshot(history, session):
    """Evaluate the latest completed bar; None means insufficient data."""
    if last_price_session(history) != session:
        return None
    if isinstance(history.columns, pd.MultiIndex):
        history = history.copy(deep=False)
        history.columns = history.columns.get_level_values(0)
    if "Low" not in history or len(history) < 80:
        return None

    closes = pd.to_numeric(history["Close"].iloc[-80:], errors="coerce")
    low = pd.to_numeric(history["Low"].iloc[-1], errors="coerce")
    if not np.isfinite(closes).all() or not (closes > 0).all() or not np.isfinite(low):
        return None
    price = float(closes.iloc[-1])
    if not 0 < low <= price:
        return None

    last_25 = closes.iloc[-25:]
    lower = float(last_25.mean() - 2 * last_25.std())
    # The two 75-bar averages share 70 bars.
    ma75_rising = float(closes.iloc[-5:].sum()) > float(closes.iloc[:5].sum())
    return {"price": price, "low": float(low), "bb_lower": lower,
            "matches": bool(ma75_rising and low <= lower)}


def _show_candidate_table(rows, labels, *, key):
    import streamlit as st

    from stocknote_candidate_view import selected_candidate

    event = st.dataframe(
        pd.DataFrame([{label: row[field] for field, label in labels} for row in rows]),
        hide_index=True,
        width="stretch",
        key=key,
        on_select="rerun",
        selection_mode="single-cell",
    )
    return selected_candidate(rows, event.selection)


def _unrestricted_rows(rows):
    restrictions = load_market_restrictions()
    return [row for row in rows if stock_code(row.get("code")) not in restrictions]


def render_daily_pullback():
    import streamlit as st

    st.header("翌朝の成行候補：75日線とBB下限", anchor="daily-pullback")
    session = latest_confirmed_session()
    snapshot = load_daily_pullback()
    if snapshot.get("price_session") != session:
        st.info(f"{session} の確定足による候補はまだ集計されていません。")
        return

    rows = _unrestricted_rows(snapshot["rows"])
    checked, target = snapshot["checked"], snapshot["target"]
    entry_session = tokyo_exchange().next_session(pd.Timestamp(session)).date().isoformat()
    st.caption(f"判定日 {session} ｜ 対象の寄り付き {entry_session} ｜ 確定足を確認 {checked}/{target} 銘柄")
    st.caption("75日線が5営業日前より高く、当日の安値がBB下限（25日・−2σ）に到達。売買成績は未検証です。")
    if not rows:
        st.info("確認できた銘柄に該当はありません。")
        return
    selected = _show_candidate_table(
        rows,
        [("code", "コード"), ("name", "銘柄名"), ("price", "判定終値"), ("low", "当日安値"),
         ("bb_lower", "BB下限（−2σ）")],
        key=f"daily_pullback_stocks_{session}",
    )
    if selected:
        from stocknote_candidate_chart import render_daily_chart

        render_daily_chart(selected, key="daily_pullback_selected_chart")


def render_daily_buy():
    import streamlit as st

    st.header("買い判定", anchor="daily-buy")
    session = latest_confirmed_session()
    snapshot = load_daily_buy()
    if snapshot.get("price_session") != session:
        st.info(f"{session} の確定足による買い判定を確認中です。")
        return

    rows = _unrestricted_rows(snapshot["rows"])
    checked = snapshot["checked"]
    target = snapshot["target"]
    selected = None
    if rows:
        selected = _show_candidate_table(
            [dict(row, status="買い", buy_reason=row.get("buy_reason", "旧判定・根拠未記録"),
                  recent_low=row.get("recent_low"),
                  recent_low_distance_pct=row.get("recent_low_distance_pct"),
                  liquidity_note=row.get("liquidity_note", "未確認"),
                  fundamental_status="未確認" if not row.get("fundamental_available") else "確認済み")
             for row in rows],
            [("status", "判定"), ("code", "コード"), ("name", "銘柄名"), ("price", "判定終値"),
             ("buy_reason", "買いの根拠"), ("recent_low", "直近5日安値"),
             ("recent_low_distance_pct", "安値までの下落率（%）"),
             ("liquidity_note", "流動性"), ("fundamental_status", "業績・財務データ")],
            key=f"daily_buy_stocks_{session}",
        )
    elif checked == target:
        st.write("買い 0銘柄")
    else:
        st.info("取得できた銘柄の中では買い判定がありません。")
    st.caption("直近安値は損失保証や損切り注文価格ではありません。寄付価格によって下落率は変わります。")
    st.caption(f"株価基準日 {session} ｜ 確定足を確認 {checked}/{target} 銘柄")
    if selected:
        from stocknote_candidate_chart import render_daily_chart

        render_daily_chart(selected, key="daily_buy_selected_chart")
