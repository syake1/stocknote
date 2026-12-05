from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import morning_scan
import stocknote_candidate_chart
import stocknote_daily_buy as daily
import stocknote_tracking as tracking
import stocknote_universe


SESSION = "2026-12-04"
APP = Path(__file__).resolve().parents[1] / "app.py"
SCRIPT = "from stocknote_daily_buy import render_daily_buy; render_daily_buy()"
BUY = {"code": "2809", "name": "買い判定銘柄", "price": 3000.0, "bb_buy_signal": True}


def test_expected_session_uses_jpx_close_holidays_and_weekends():
    assert daily.latest_confirmed_session("2026-12-04 15:44+09:00") == "2026-12-03"
    assert daily.latest_confirmed_session("2026-12-04 15:45+09:00") == SESSION
    assert daily.latest_confirmed_session("2026-12-05 10:00+09:00") == SESSION
    assert daily.latest_confirmed_session("2026-11-23 17:00+09:00") == "2026-11-20"


def test_snapshot_filters_watch_rows_and_keeps_a_better_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DAILY_BUY_PATH", tmp_path / "buy.json")
    watch = dict(BUY, code="5192", bb_buy_signal=False)
    assert tracking.save_daily_buy(SESSION, [watch, BUY], checked=2, target=2)
    assert not tracking.save_daily_buy(SESSION, [], checked=1, target=2)
    assert not tracking.save_daily_buy("2026-12-03", [], checked=2, target=2)
    assert [row["code"] for row in tracking.load_daily_buy()["rows"]] == ["2809"]
    assert tracking.save_daily_buy(SESSION, [], checked=2, target=2)
    assert tracking.load_daily_buy()["rows"] == []


def test_sidebar_page_displays_clear_buy_from_the_latest_snapshot(monkeypatch):
    monkeypatch.setattr(daily, "latest_confirmed_session", lambda: SESSION)
    monkeypatch.setattr(daily, "load_daily_buy", lambda: {
        "price_session": SESSION, "checked": 786, "target": 786, "rows": [BUY],
    })
    monkeypatch.setattr(tracking, "load_active", lambda: [])
    monkeypatch.setattr(stocknote_universe, "load_universe", lambda: (None, None))
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.switch_page("pages/1_統合スキャナー.py").run()
    assert not app.exception
    assert app.header[0].value == "買い判定"
    assert app.dataframe[0].value[["判定", "コード"]].values.tolist() == [["買い", "2809"]]
    assert any(SESSION in caption.value for caption in app.caption)


def test_old_result_and_complete_zero_are_distinct(monkeypatch):
    monkeypatch.setattr(daily, "latest_confirmed_session", lambda: SESSION)
    snapshot = {"price_session": "2026-12-03", "checked": 2, "target": 2, "rows": [BUY]}
    monkeypatch.setattr(daily, "load_daily_buy", lambda: snapshot)
    app = AppTest.from_string(SCRIPT).run()
    assert not app.dataframe
    assert any("確認中" in notice.value for notice in app.info)

    snapshot.update(price_session=SESSION, rows=[])
    app.run()
    assert any(item.value == "買い 0銘柄" for item in app.markdown)


def test_selecting_a_daily_buy_opens_only_its_chart(monkeypatch):
    second = dict(BUY, code="9007", name="小田急電鉄")
    monkeypatch.setattr(daily, "latest_confirmed_session", lambda: SESSION)
    monkeypatch.setattr(daily, "load_daily_buy", lambda: {
        "price_session": SESSION, "checked": 2, "target": 2, "rows": [BUY, second],
    })
    calls = []
    selection = {"cells": []}
    monkeypatch.setattr(st, "dataframe", lambda *args, **kwargs: SimpleNamespace(selection=selection))
    monkeypatch.setattr(
        stocknote_candidate_chart, "render_daily_chart", lambda row, **kwargs: calls.append(row["code"]),
    )
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert calls == []

    selection["cells"] = [(1, "銘柄名")]
    app.run()
    assert not app.exception
    assert calls == ["9007"]


def test_display_only_scan_ignores_an_old_or_missing_bar_and_does_not_notify(tmp_path, monkeypatch):
    universe = tmp_path / "watchlist.csv"
    pd.DataFrame({"コード": ["2809", "5192", "8185"], "銘柄名": ["A", "B", "C"]}).to_csv(universe, index=False)
    price_days = {"2809": SESSION, "5192": "2026-12-03", "8185": SESSION}
    rows = {
        code: pd.DataFrame({"Close": [3000.0 if code != "8185" else float("nan")]}, index=pd.to_datetime([day]))
        for code, day in price_days.items()
    }
    monkeypatch.setattr(morning_scan, "UNIVERSE", universe)
    monkeypatch.setattr(morning_scan, "latest_confirmed_session", lambda now: SESSION)
    monkeypatch.setattr(morning_scan, "completed_daily_history", lambda hist, now: hist)
    monkeypatch.setattr(morning_scan, "download_daily_history", rows.__getitem__)
    monkeypatch.setattr(morning_scan, "score_one", lambda code, name, **kwargs: dict(BUY, code=code, score=90.0))
    monkeypatch.setattr(morning_scan, "get_fundamentals", lambda code: {})
    monkeypatch.setattr(tracking, "DAILY_BUY_PATH", tmp_path / "buy.json")

    def unexpected(*args, **kwargs):
        raise AssertionError("Buy-display-only scan must not notify or change tracking")

    monkeypatch.setattr(morning_scan, "merge_new_candidates", unexpected)
    monkeypatch.setattr(morning_scan, "notify", unexpected)
    morning_scan.main(buy_display_only=True)
    assert tracking.load_daily_buy() == {
        "price_session": SESSION, "checked": 1, "target": 3,
        "rows": [{"code": "2809", "name": BUY["name"], "price": BUY["price"]}],
    }
