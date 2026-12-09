"""An in-app daily candlestick chart for the selected monitored candidate."""
import pandas as pd
import streamlit as st

from stocknote_candidate_view import candidate_code


DAILY_BOLLINGER_WINDOW = 25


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


@st.cache_data(ttl=900, max_entries=100, show_spinner=False)
def load_daily_prices(code):
    import yfinance as yf

    if not candidate_code(code):
        return pd.DataFrame()
    frame = yf.download(
        f"{code}.T", period="1y", interval="1d", auto_adjust=False,
        progress=False, threads=False,
    )
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    columns = ["Open", "High", "Low", "Close"]
    if not set(columns).issubset(frame.columns):
        return pd.DataFrame()
    frame = frame[columns].apply(pd.to_numeric, errors="coerce").dropna()
    frame.index = pd.to_datetime(frame.index).tz_localize(None)
    frame["BB中心"], frame["BB上限"], frame["BB下限"] = daily_bollinger(frame["Close"])
    return frame.rename_axis("Date").reset_index().tail(130)


def render_daily_chart(candidate, *, key=None):
    import plotly.graph_objects as go

    code = candidate_code(candidate.get("code"))
    name = candidate.get("name") or code
    st.subheader(f"{code} {name} の日足チャート")
    try:
        with st.spinner("日足チャートを読み込んでいます…"):
            frame = load_daily_prices(code)
    except Exception:
        frame = pd.DataFrame()
    if frame.empty:
        st.info("この銘柄の日足データは現在取得できません。")
        if code:
            st.link_button("Yahoo!ファイナンスでチャートを開く", f"https://finance.yahoo.co.jp/quote/{code}.T/chart")
        return
    chart = go.Figure(
        data=[
            go.Candlestick(
                x=frame["Date"],
                open=frame["Open"],
                high=frame["High"],
                low=frame["Low"],
                close=frame["Close"],
                increasing_line_color="#ef5350",
                decreasing_line_color="#42a5f5",
                name=f"{code} {name}",
            )
        ]
    )
    add_daily_bollinger(chart, frame["Date"], frame["BB中心"], frame["BB上限"], frame["BB下限"])
    format_daily_chart(chart)
    st.plotly_chart(chart, width="stretch", key=key, config={"displayModeBar": False})
    st.caption("1本が1営業日です。赤は始値以上で終了、青は始値より下で終了。直近約6か月を表示しています。")
