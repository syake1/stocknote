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
from stocknote_decline_counter import completed_daily_history


SESSION = "2026-12-04"
APP = Path(__file__).resolve().parents[1] / "app.py"
SCRIPT = "from stocknote_daily_buy import render_daily_buy; render_daily_buy()"
BUY = {"code": "2809", "name": "買い判定銘柄", "price": 3000.0, "bb_buy_signal": True,
       "average_turnover_20d": 100_000_000}


def pullback_bars():
    index = pd.bdate_range(end=SESSION, periods=80)
    return pd.DataFrame(
        {"Close": [100] * 75 + [109, 110, 111, 112, 103], "Low": [90.0] * 80},
        index=index,
    )


def test_early_pullback_accepts_a_lower_band_touch_without_rebound():
    bars = pullback_bars()
    result = daily.daily_pullback_snapshot(bars, SESSION)
    assert result["matches"]
    assert bars["Close"].iloc[-1] < bars["Close"].iloc[-2]
    assert bars["Close"].iloc[-1] < bars["Close"].iloc[-5:].mean()

    bars.loc[SESSION, "Low"] = result["bb_lower"]
    assert daily.daily_pullback_snapshot(bars, SESSION)["matches"]
    bars.loc[SESSION, "Low"] += 0.01
    assert not daily.daily_pullback_snapshot(bars, SESSION)["matches"]


def test_early_pullback_requires_rising_ma75_and_usable_latest_bar():
    bars = pullback_bars()
    bars.iloc[:5, bars.columns.get_loc("Close")] = [109, 110, 111, 112, 103]
    assert not daily.daily_pullback_snapshot(bars, SESSION)["matches"]
    bars.iloc[0, bars.columns.get_loc("Close")] = 125
    assert not daily.daily_pullback_snapshot(bars, SESSION)["matches"]
    assert daily.daily_pullback_snapshot(bars.iloc[:-1], SESSION) is None

    bars.loc[SESSION, "Low"] = float("nan")
    assert daily.daily_pullback_snapshot(bars, SESSION) is None


def test_incomplete_next_bar_cannot_create_early_pullback():
    bars = pullback_bars()
    bars.loc[SESSION, "Low"] = 103
    bars.loc[pd.Timestamp("2026-12-07")] = {"Close": 105, "Low": 90}
    confirmed = completed_daily_history(bars, now="2026-12-07 11:00+09:00")
    assert not daily.daily_pullback_snapshot(confirmed, SESSION)["matches"]


def test_next_opening_section_uses_the_latest_snapshot_and_lists_matches(monkeypatch):
    monkeypatch.setattr(daily, "latest_confirmed_session", lambda: SESSION)
    snapshot = {"price_session": "2026-12-03", "checked": 1, "target": 2,
                "rows": [dict(BUY, low=2800, bb_lower=2810)]}
    monkeypatch.setattr(daily, "load_daily_pullback", lambda: snapshot)
    app = AppTest.from_string("from stocknote_daily_buy import render_daily_pullback; render_daily_pullback()").run()
    assert not app.exception
    assert not app.dataframe
    snapshot["price_session"] = SESSION
    app.run()
    assert not app.exception
    assert app.dataframe[0].value["コード"].tolist() == ["2809"]
    assert any("対象の寄り付き 2026-12-07" in caption.value for caption in app.caption)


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
    assert app.header[0].value == "翌朝の成行候補：75日線とBB下限"
    assert any(header.value == "買い判定" for header in app.header)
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


def test_existing_daily_snapshot_demotes_low_or_unconfirmed_liquidity(monkeypatch):
    monkeypatch.setattr(daily, "latest_confirmed_session", lambda: SESSION)
    monkeypatch.setattr(daily, "load_daily_buy", lambda: {
        "price_session": SESSION, "checked": 3, "target": 3,
        "rows": [dict(BUY, code="8025", average_turnover_20d=2_798_325),
                 dict(BUY, code="6758", average_turnover_20d=78_032_299_220),
                 dict(BUY, code="1234", average_turnover_20d=None)],
    })
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert app.dataframe[0].value[["判定", "コード"]].values.tolist() == [["買い", "6758"]]
    assert app.dataframe[1].value["コード"].tolist() == ["8025", "1234"]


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
        "rows": [{"code": "2809", "name": BUY["name"], "price": BUY["price"],
                  "average_turnover_20d": BUY["average_turnover_20d"], "fundamental_available": 0}],
    }


def test_scan_saves_early_candidate_even_if_regular_buy_fails(tmp_path, monkeypatch):
    universe = tmp_path / "watchlist.csv"
    pd.DataFrame({"コード": ["2809", "5192"], "銘柄名": ["A", "B"]}).to_csv(universe, index=False)
    bars = pullback_bars()
    monkeypatch.setattr(morning_scan, "UNIVERSE", universe)
    monkeypatch.setattr(morning_scan, "latest_confirmed_session", lambda now: SESSION)
    monkeypatch.setattr(morning_scan, "completed_daily_history", lambda hist, now: hist)
    monkeypatch.setattr(morning_scan, "download_daily_history", lambda code: bars if code == "2809" else bars.iloc[:-1])
    monkeypatch.setattr(morning_scan, "score_one", lambda *args, **kwargs: None)
    monkeypatch.setattr(tracking, "DAILY_BUY_PATH", tmp_path / "buy.json")
    monkeypatch.setattr(tracking, "DAILY_PULLBACK_PATH", tmp_path / "pullback.json")

    morning_scan.main(buy_display_only=True)

    assert tracking.load_daily_buy()["rows"] == []
    snapshot = tracking.load_daily_pullback()
    assert snapshot["price_session"] == SESSION
    assert (snapshot["checked"], snapshot["target"]) == (1, 2)
    assert [row["code"] for row in snapshot["rows"]] == ["2809"]


def test_scan_does_not_promote_designated_stocks_for_either_buy_rule(tmp_path, monkeypatch):
    universe = tmp_path / "watchlist.csv"
    pd.DataFrame({"コード": ["4714"], "銘柄名": ["リソー教育グループ"]}).to_csv(universe, index=False)
    monkeypatch.setattr(morning_scan, "UNIVERSE", universe)
    monkeypatch.setattr(morning_scan, "latest_confirmed_session", lambda now: SESSION)
    monkeypatch.setattr(morning_scan, "completed_daily_history", lambda hist, now: hist)
    monkeypatch.setattr(morning_scan, "download_daily_history", lambda code: pullback_bars())
    monkeypatch.setattr(morning_scan, "load_market_restrictions", lambda: {"4714": "監理銘柄（確認中）"})
    monkeypatch.setattr(tracking, "DAILY_BUY_PATH", tmp_path / "buy.json")
    monkeypatch.setattr(tracking, "DAILY_PULLBACK_PATH", tmp_path / "pullback.json")
    monkeypatch.setattr(morning_scan, "score_one", lambda *args, **kwargs: dict(BUY, score=95))

    morning_scan.main(buy_display_only=True)
    assert tracking.load_daily_buy()["rows"] == []
    assert tracking.load_daily_pullback()["rows"] == []
