import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from stocknote_decline_counter import completed_daily_history
import stocknote_trend_events as trend


SESSION = "2026-12-08"


def test_ichimoku_is_reported_on_completion_only_and_excludes_open_bar():
    close = pd.Series([100] * 90 + list(range(101, 110)), index=pd.bdate_range(end=SESSION, periods=99))
    daily = pd.DataFrame({"Close": close, "High": close + 1, "Low": close - 1})
    assert trend.trend_event_snapshot(daily, SESSION)["ichimoku"] is True
    prior = daily.iloc[:-1]
    assert not trend.trend_event_snapshot(prior, prior.index[-1].date().isoformat())["ichimoku"]

    before_close = completed_daily_history(daily, now=f"{SESSION} 14:00+09:00")
    assert trend.trend_event_snapshot(before_close, SESSION) is None

    daily.loc[pd.Timestamp("2026-12-09")] = {"Close": 110, "High": 111, "Low": 109}
    assert not trend.trend_event_snapshot(daily, "2026-12-09")["ichimoku"]


@pytest.mark.parametrize(("macd", "signal", "expected"), [
    ([0.1, 0.2], [0.15, 0.16], "0ライン上でGC"),
    ([-0.1, 0.1], [0.0, 0.02], "GC・0ライン同日上抜け"),
    ([-0.1, 0.1], [-0.2, -0.17], "GC後の0ライン上抜け"),
    ([-0.2, -0.1], [-0.15, -0.14], ""),
    ([0.1, 0.2], [0.05, 0.07], ""),
    ([-0.1, 0.1], [0.0, 0.12], ""),
    ([0.3, 0.2], [0.35, 0.19], ""),
])
def test_macd_needs_upward_confirmation(macd, signal, expected):
    assert trend._macd_event(pd.Series(macd), pd.Series(signal)) == expected


def test_display_prioritizes_both_and_excludes_restricted_symbols(tmp_path, monkeypatch):
    rows = [
        {"code": "2809", "name": "MACDのみ", "price": 3000, "ichimoku": False, "macd_event": "0ライン上でGC"},
        {"code": "4714", "name": "対象外", "price": 293, "ichimoku": True, "macd_event": "0ライン上でGC"},
        {"code": "9007", "name": "両方", "price": 1772, "ichimoku": True, "macd_event": "GC後の0ライン上抜け"},
    ]
    monkeypatch.setattr(trend, "TREND_EVENTS_PATH", tmp_path / "trends.json")
    monkeypatch.setattr(trend, "latest_confirmed_session", lambda: SESSION)
    monkeypatch.setattr(trend, "load_market_restrictions", lambda: {"4714": "監理銘柄（確認中）"})
    assert trend.save_trend_events(SESSION, rows, checked=4, target=5)
    app = AppTest.from_string(
        "from stocknote_trend_events import render_trend_event_candidates; render_trend_event_candidates()"
    ).run()
    assert not app.exception
    assert app.dataframe[0].value["コード"].tolist() == ["9007", "2809"]
    assert any("三役好転 1銘柄" in item.value for item in app.caption)
