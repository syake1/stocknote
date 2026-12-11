import json

import pandas as pd
from streamlit.testing.v1 import AppTest

import stocknote_candidate_chart as chart


SESSION = "2026-12-11"


def bars(rows, dates):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.to_datetime(dates))


def test_chart_fetches_the_missing_confirmed_candle(monkeypatch):
    import yfinance as yf

    requests = []

    def download(ticker, **options):
        requests.append((ticker, options))
        if options.get("period") == "1y":
            return bars([[4710, 4900, 4705, 4900], [4850, 4900, 4800, 4850]], ["2026-12-10", "2026-12-14"])
        return bars([[4789, 4897, 4761, 4848]], [SESSION])

    monkeypatch.setattr(yf, "download", download)
    monkeypatch.setattr(chart, "latest_confirmed_session", lambda: SESSION)
    chart.load_daily_prices.clear()
    try:
        app = AppTest.from_string(
            'from stocknote_candidate_chart import render_daily_chart\n'
            'render_daily_chart({"code": "7453"})'
        ).run()
        assert not app.exception
        assert app.caption[0].value == "最終足：2026-12-11 ｜ 終値：4,848円"
        assert not app.warning
        trace = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
        assert trace["x"][-1].startswith(SESSION)
        assert trace["increasing"]["fillcolor"] == chart.CANDLE_UP
        assert trace["decreasing"]["fillcolor"] == chart.CANDLE_DOWN
        assert len(requests) == 2
        assert requests[-1][1]["start"] == SESSION and requests[-1][1]["end"] == "2026-12-12"
    finally:
        chart.load_daily_prices.clear()


def test_chart_does_not_label_an_older_candle_as_current(monkeypatch):
    monkeypatch.setattr(chart, "latest_confirmed_session", lambda: SESSION)
    old = bars([[4710, 4900, 4705, 4900]], ["2026-12-10"]).rename_axis("Date").reset_index()
    for column in ("BB中心", "BB上限", "BB下限"):
        old[column] = float("nan")
    monkeypatch.setattr(chart, "load_daily_prices", lambda code, session: old)
    app = AppTest.from_string(
        'from stocknote_candidate_chart import render_daily_chart\n'
        'render_daily_chart({"code": "7453"})'
    ).run()
    assert not app.exception
    assert app.caption[0].value == "最終足：2026-12-10 ｜ 終値：4,900円"
    assert "2026-12-11の確定日足は未取得" in app.warning[0].value
