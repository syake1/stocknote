"""The saved surge scan, independent of the manual SBI scan."""

import pandas as pd
import streamlit as st

from stocknote_candidate_chart import render_daily_chart
from stocknote_candidate_view import candidate_code, selected_candidate
from stocknote_surge import (
    load_surge_backtest,
    load_surge_candidates,
    market_order_decision,
)


def _show_stocks(rows, key):
    columns = [
        "コード", "銘柄名", "業種", "判定日", "終値", "前日比%",
        "出来高倍率", "直近5日高値", "5日線乖離%", "理由",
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
            "直近5日高値": st.column_config.NumberColumn(format="¥%,.1f"),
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
    st.header("急騰初動・買い候補", anchor="surge-candidates")
    rows, meta = load_surge_candidates()
    meta = meta if isinstance(meta, dict) else {}
    updated_at = meta.get("updated_at")
    if rows.empty and not meta:
        st.info("急騰スキャンの結果はまだ保存されていません。")
        return
    if updated_at:
        st.caption(f"全市場スキャン更新（日本時間）：{updated_at}")
    if not rows.empty and not {"コード", "銘柄名", "判定"}.issubset(rows.columns):
        st.warning("保存結果の形式を確認できませんでした。")
        return

    fresh = _recent_update(updated_at)
    passed = meta.get("verification_passed") is True
    if not fresh:
        st.warning("更新が古いか、更新時刻を確認できません。以下は前回の結果です。")
    if not rows.empty and "判定日" in rows:
        dates = rows["判定日"].dropna().astype(str).unique()
        if len(dates) == 1:
            st.caption(f"判定日足：{dates[0]}")
    if rows.empty:
        morning = watch = rows
    else:
        morning = rows[rows["判定"].eq("朝成候補")]
        watch = rows[rows["判定"].eq("監視")]

    eligible = fresh and passed
    st.subheader(f"朝成買い候補（{len(morning) if eligible else 0}銘柄）", anchor=False)
    if eligible and not morning.empty:
        _show_stocks(morning, "surge_buy_stocks")
        _show_opening_check(morning)
    elif eligible:
        st.info("今回のスキャンでは買い条件に該当する銘柄はありません。")
    if not eligible and not morning.empty:
        with st.expander("前回保存された朝成候補（参考）"):
            _show_stocks(morning, "surge_previous_buy_stocks")

    flags = watch.get("先回り監視", pd.Series(False, index=watch.index))
    is_early = flags.astype(str).str.lower().eq("true")
    early = watch.loc[is_early]
    regular = watch.loc[~is_early]
    if not regular.empty:
        label = "寄り付き後の買い検討候補" if fresh else "前回の寄り付き後の買い検討候補（参考）"
        st.subheader(f"{label}（{len(regular)}銘柄）", anchor=False)
        st.caption("寄り付き後に5日線を維持できるか確認する銘柄です。")
        _show_stocks(regular, "surge_watch_stocks")
    st.subheader(f"先回り監視（{len(early)}銘柄）", anchor=False)
    st.caption("買いサインではありません。")
    if early.empty:
        if "先回り監視" in rows:
            st.info("今回、新たに先回り条件を満たした銘柄はありません。")
        else:
            st.info("先回り監視は対応版のスキャン結果が保存されると表示します。")
    else:
        _show_stocks(early, "surge_early_stocks")


    summary = load_surge_backtest()
    if not summary.empty or fresh:
        with st.expander("朝成りバックテスト"):
            if fresh and not passed:
                st.caption("今回の成行検証は基準未達です。")
            if not summary.empty:
                st.dataframe(summary, hide_index=True, width="stretch")
