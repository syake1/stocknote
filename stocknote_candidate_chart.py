"""An in-app daily candlestick chart for the selected monitored candidate."""
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from stocknote_candidate_view import candidate_code
from stocknote_daily_buy import latest_confirmed_session


DAILY_BOLLINGER_WINDOW = 25
CANDLE_UP = "#f43f5e"
CANDLE_DOWN = "#22d3ee"


def daily_bollinger(close):
    window = close.rolling(DAILY_BOLLINGER_WINDOW)
    center = window.mean()
    spread = 2 * window.std()
    return center, center + spread, center - spread


def add_daily_bollinger(chart, dates, center, upper, lower):
    import plotly.graph_objects as go

    for values, label, color, dash in (
        (center, "BB中心（25日線）", "#facc15", "dot"),
        (upper, "BB上限（＋2σ）", "#38bdf8", "solid"),
        (lower, "BB下限（−2σ）", "#f472b6", "solid"),
    ):
        chart.add_trace(go.Scatter(
            x=dates, y=values, mode="lines", name=label,
            line=dict(color=color, width=2, dash=dash),
        ))


def format_daily_chart(chart):
    chart.update_layout(
        height=660,
        hovermode="x unified",
        xaxis=dict(
            type="date", rangeslider_visible=False, nticks=7,
            tickformat="%-m月", hoverformat="%Y年%-m月%-d日",
        ),
        yaxis=dict(title="株価（円）", tickformat=",.0f", automargin=True),
        legend=dict(orientation="h", y=1.02, yanchor="bottom"),
        margin=dict(l=14, r=18, t=68, b=40),
        showlegend=True,
    )
    return chart


def confirmed_chart_bars(frame, session):
    if frame is None or frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = frame.columns.get_level_values(0)
    columns = ["Open", "High", "Low", "Close"]
    if not set(columns).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("Asia/Tokyo").tz_localize(None)
    frame.index = frame.index.normalize()
    frame = frame.loc[~frame.index.duplicated(keep=False)]
    return frame.loc[frame.index <= pd.Timestamp(session)].sort_index()


@st.cache_data(ttl=180, max_entries=100, show_spinner=False)
def load_daily_prices(code, session):
    import yfinance as yf

    if not candidate_code(code):
        return pd.DataFrame()

    def download(**dates):
        try:
            bars = yf.download(
                f"{code}.T", interval="1d", auto_adjust=False,
                progress=False, threads=False, timeout=5, **dates,
            )
        except Exception:
            return pd.DataFrame()
        return confirmed_chart_bars(bars, session)

    frame = download(period="1y")
    target = pd.Timestamp(session)
    if target not in frame.index:
        end = (date.fromisoformat(session) + timedelta(days=1)).isoformat()
        latest = download(start=session, end=end)
        if target in latest.index:
            frame = pd.concat([frame, latest.loc[[target]]]).sort_index()
    if frame.empty:
        return frame
    frame["BB中心"], frame["BB上限"], frame["BB下限"] = daily_bollinger(frame["Close"])
    return frame.rename_axis("Date").reset_index().tail(130)


def render_daily_chart(candidate, *, key=None):
    import plotly.graph_objects as go

    code = candidate_code(candidate.get("code"))
    name = candidate.get("name") or code
    st.subheader(f"{code} {name} の日足チャート")
    session = latest_confirmed_session()
    try:
        with st.spinner("日足チャートを読み込んでいます…"):
            frame = load_daily_prices(code, session)
    except Exception:
        frame = pd.DataFrame()
    if frame.empty:
        st.info(f"{session}時点の確定日足データを取得できませんでした。")
        if code:
            st.link_button("Yahoo!ファイナンスでチャートを開く", f"https://finance.yahoo.co.jp/quote/{code}.T/chart")
        return
    last = frame.iloc[-1]
    last_date = last["Date"].date().isoformat()
    last_close = f'{last["Close"]:,.2f}'.rstrip("0").rstrip(".")
    st.caption(f"最終足：{last_date} ｜ 終値：{last_close}円")
    if last_date != session:
        st.warning(f"{session}の確定日足は未取得です。チャートは{last_date}までです。")
        st.link_button("Yahoo!ファイナンスで日足を確認", f"https://finance.yahoo.co.jp/quote/{code}.T/history")
    chart = go.Figure(
        data=[
            go.Candlestick(
                x=frame["Date"],
                open=frame["Open"],
                high=frame["High"],
                low=frame["Low"],
                close=frame["Close"],
                increasing_line_color=CANDLE_UP, increasing_fillcolor=CANDLE_UP,
                decreasing_line_color=CANDLE_DOWN, decreasing_fillcolor=CANDLE_DOWN,
                name=f"{code} {name}",
            )
        ]
    )
    add_daily_bollinger(chart, frame["Date"], frame["BB中心"], frame["BB上限"], frame["BB下限"])
    format_daily_chart(chart)
    st.plotly_chart(chart, width="stretch", key=key, config={"displayModeBar": False})
    st.caption("赤：陽線（終値が始値より上） ｜ 青：陰線（終値が始値より下）")
