"""The saved surge scan, independent of the manual SBI scan."""

import pandas as pd
import streamlit as st

from stocknote_candidate_chart import render_daily_chart
from stocknote_candidate_view import candidate_code, selected_candidate
from stocknote_market_status import load_market_restrictions, stock_code
from stocknote_surge import (
    load_surge_candidates,
    market_order_decision,
)


def _show_stocks(rows, key):
    columns = [
        "コード", "銘柄名", "業種", "判定日", "終値", "前日比%",
        "出来高倍率", "5日線乖離%", "理由",
    ]
    event = st.dataframe(
        rows[[column for column in columns if column in rows]],
        key=key,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-cell",
        column_config={
            "終値": st.column_config.NumberColumn(format="¥%,.1f"),
            "前日比%": st.column_config.NumberColumn(format="%+.2f%%"),
            "5日線乖離%": st.column_config.NumberColumn(format="%+.2f%%"),
            "出来高倍率": st.column_config.NumberColumn(format="%.2f倍"),
        },
    )
    selected = selected_candidate(rows.to_dict("records"), event.selection)
    if selected and (code := candidate_code(selected["コード"])):
        render_daily_chart({"code": code, "name": selected["銘柄名"]}, key=f"{key}_chart")


def _recent_update(updated_at):
    try:
        updated = pd.Timestamp(updated_at)
        if pd.isna(updated):
            return False
    except (TypeError, ValueError):
        return False
    updated = updated.tz_localize("Asia/Tokyo") if updated.tzinfo is None else updated.tz_convert("Asia/Tokyo")
    return pd.Timedelta(0) <= pd.Timestamp.now(tz="Asia/Tokyo") - updated <= pd.Timedelta(hours=36)


def _show_opening_check(rows):
    by_label = {
        f"{row['コード']} {row['銘柄名']}": row
        for row in rows.to_dict("records")
    }
    with st.expander("SBIの寄り付き気配を確認"):
        choice = st.selectbox("朝成買い候補", list(by_label), key="surge_opening_stock")
        row = by_label[choice]
        signal_close = pd.to_numeric(row.get("終値"), errors="coerce")
        if pd.isna(signal_close) or signal_close <= 0:
            st.info("判定日の終値がないため、気配との比較はできません。")
            return
        st.caption(f"比較基準：判定日の終値 ¥{float(signal_close):,.1f}")
        price = st.number_input(
            "SBIの寄り付き気配値", min_value=0.0, step=0.1,
            value=None, key=f"surge_opening_price_{row['コード']}_{row.get('判定日', '')}",
        )
        if price is not None:
            decision, gap = market_order_decision(price, signal_close)
            if gap is not None:
                st.write(f"**{decision}**：気配ギャップ {gap:+.2f}%")


def render_saved_surge_candidates():
    rows, meta = load_surge_candidates()
    meta = meta if isinstance(meta, dict) else {}
    eligible = _recent_update(meta.get("updated_at")) and meta.get("verification_passed") is True
    required = {"コード", "銘柄名", "判定"}
    buy = rows.iloc[:0]
    if eligible and required.issubset(rows.columns):
        restrictions = load_market_restrictions()
        buy = rows.loc[rows["判定"].eq("朝成候補") & ~rows["コード"].map(stock_code).isin(restrictions)]

    st.header(f"朝成買い候補（{len(buy)}銘柄）", anchor="surge-candidates")
    if buy.empty:
        return

    _show_stocks(buy, "surge_buy_stocks")
    _show_opening_check(buy)
