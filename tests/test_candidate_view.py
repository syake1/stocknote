from datetime import date

import pandas as pd
from streamlit.testing.v1 import AppTest

import stocknote_daily_buy
from stocknote_candidate_view import (
    candidate_code,
    candidate_day,
    candidate_row,
    candidate_status,
    confirmed_closes,
    load_candidate_closes,
    price_change,
    selected_candidate,
    signed_change,
    visible_candidates,
    watchlist_closes,
)


SESSION = "2026-12-09"
ODAKYU = {"code": "9007", "name": "小田急電鉄", "first_price": 1772, "current_price": 1752,
          "updated_at": "2026-12-07T13:49:32+09:00"}


def test_price_changes_use_detection_price_and_preserve_decimal_yen():
    row = candidate_row(ODAKYU, close=1774.5, session=SESSION)
    assert row["確定終値（円）"] == 1774.5
    assert row["終値の日付"] == SESSION
    assert row["前日比"] == "—"
    assert row["初回検出比"] == "+2.5円 (+0.14%)"
    assert row["監視状態の更新日時"] == ODAKYU["updated_at"]
    assert "現在値" not in row


def test_falling_and_unchanged_prices():
    amount, percent = price_change(200, 190)
    assert signed_change(amount) == "-10円"
    assert signed_change(percent, percent=True) == "-5.00%"
    assert signed_change(0) == "0円"
    assert signed_change(-0.0001, percent=True) == "0.00%"


def test_missing_or_invalid_prices_are_not_reported_as_zero():
    for first, current in [(None, 100), (0, 100), (100, None), (100, float("nan")), (100, -1)]:
        row = candidate_row({"first_price": first}, close=current, session=SESSION)
        assert row["前日比"] == "—"
        assert row["初回検出比"] == "—"


def test_fetch_failure_does_not_relabel_saved_price_as_latest(monkeypatch):
    import yfinance as yf

    def offline(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(yf, "download", offline)
    load_candidate_closes.clear()
    try:
        assert load_candidate_closes(("9007",), SESSION, "2026-12-08") == ({}, {})
    finally:
        load_candidate_closes.clear()
    row = candidate_row(ODAKYU, session=SESSION)
    assert row["確定終値（円）"] is None
    assert row["終値の日付"] is None
    assert row["前日比"] == "—"
    assert row["初回検出比"] == "—"


def test_exact_session_excludes_older_and_incomplete_bars():
    frame = pd.DataFrame({"Close": [1756.5, 1739, 1774.5], "Adj Close": [1745, 1730, 1760]},
                         index=pd.date_range("2026-12-07", periods=3, tz="Asia/Tokyo"))
    prior_session = stocknote_daily_buy.latest_confirmed_session("2026-12-09 14:00+09:00")
    assert confirmed_closes(frame, ("9007",), prior_session) == {"9007": 1739.0}
    assert confirmed_closes(frame.iloc[:-1], ("9007",), SESSION) == {}
    assert confirmed_closes(frame, ("9007",), SESSION) == {"9007": 1774.5}


def test_watch_table_requests_only_watch_codes_and_renders_exact_decimal(monkeypatch):
    import yfinance as yf
    import stocknote_candidate_chart

    columns = pd.MultiIndex.from_tuples([("9007.T", "Close"), ("8331.T", "Close"), ("7453.T", "Close")])
    prices = pd.DataFrame(
        [[1740, 2380, 4736], [float("nan"), 2399.5, 4900], [1774.5, float("nan"), 4848], [1780, 2400, 4850]],
        columns=columns, index=pd.to_datetime(["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14"]),
    )
    calls = []

    def download(tickers, **kwargs):
        calls.append((tickers, kwargs))
        return prices

    monkeypatch.setattr(yf, "download", download)
    monkeypatch.setattr(stocknote_daily_buy, "latest_confirmed_session", lambda: "2026-12-11")
    monkeypatch.setattr(stocknote_candidate_chart, "load_daily_prices", lambda code, session: pd.DataFrame())
    load_candidate_closes.clear()
    try:
        app = AppTest.from_string(
            'from stocknote_candidate_view import render_candidate_table\n'
            f'render_candidate_table([{ODAKYU!r}, {{"code": "8331", "current_price": 2399.5}}, '
            '{"code": "7453", "first_price": 4711}])'
        ).run()
        assert not app.exception
        (tickers, options), = calls
        assert tickers == ["7453.T", "8331.T", "9007.T"]
        assert options["period"] == "1mo"
        assert options["interval"] == "1d" and not options["auto_adjust"]
        first, second, ryohin = app.dataframe[0].value.to_dict("records")
        assert first["確定終値（円）"] == 1774.5
        assert first["終値の日付"] == "2026-12-11"
        assert first["前日比"] == "—"
        assert pd.isna(second["確定終値（円）"])
        assert second["前日比"] == "—"
        assert ryohin["前日比"] == "-52円 (-1.06%)"
        assert ryohin["初回検出比"] == "+137円 (+2.91%)"
        assert "終値が未取得の1銘柄" in app.info[0].value
    finally:
        load_candidate_closes.clear()


def test_watchlist_falls_back_to_confirmed_chart_dates_only(monkeypatch):
    import stocknote_candidate_chart
    import stocknote_candidate_view

    def daily_prices(code, session):
        assert session == "2026-12-11"
        if code == "7453":
            return pd.DataFrame({"Date": pd.to_datetime(["2026-12-10", "2026-12-11"]), "Close": [4900, 4848]})
        return pd.DataFrame({"Date": pd.to_datetime(["2026-12-09", "2026-12-10"]), "Close": [1756, 1770]})

    monkeypatch.setattr(stocknote_candidate_view, "load_candidate_closes", lambda *args: ({}, {}))
    monkeypatch.setattr(stocknote_candidate_chart, "load_daily_prices", daily_prices)
    prices, previous = watchlist_closes(("7453", "9007"), "2026-12-11", "2026-12-10")
    assert prices == {"7453": 4848}
    assert previous == {"7453": 4900, "9007": 1770}


def test_codes_are_plain_text_and_support_alphanumeric_tickers():
    assert candidate_code("135a.T") == "135A"
    assert candidate_row({"code": "135A"})["コード"] == "135A"
    assert candidate_code(None) is None
    assert candidate_code("bad/url") is None


def test_clicking_any_cell_selects_that_candidates_chart():
    candidates = [{"code": "1234"}, {"code": "135A"}]
    assert selected_candidate(candidates, {"cells": [[1, "銘柄名"]]}) == candidates[1]
    assert selected_candidate(candidates, {"cells": [[0, "コード"]]}) == candidates[0]
    assert selected_candidate(candidates, {"cells": [[3, "コード"]]}) is None
    assert selected_candidate(candidates, {}) is None


def test_candidate_day_starts_at_one_and_uses_current_day_not_stale_elapsed():
    candidate = {"first_seen_at": "2026-10-16T17:31:41+09:00", "elapsed_days": 0}
    assert candidate_day(candidate, today=date(2026, 10, 16)) == 1
    assert candidate_day(candidate, today=date(2026, 10, 19)) == 4
    assert candidate_day({"elapsed_days": 2}, today=date(2026, 10, 19)) == 3
    assert candidate_day({}, today=date(2026, 10, 19)) is None


def test_legacy_rows_without_bb_decision_are_not_promoted_by_ma5():
    waiting = {"status": "買い候補", "elapsed_days": 2, "ma5_cross_up": False}
    buying = {"status": "監視中", "elapsed_days": 2, "ma5_cross_up": True}
    assert candidate_status(waiting) == "監視"
    assert candidate_status(buying) == "監視"


def test_visible_candidates_keeps_legacy_rule_rows():
    rows = [
        {"code": "1234", "entry_rule_version": None},
        {"code": "5678", "entry_rule_version": 5},
        {"code": "", "entry_rule_version": 5},
    ]
    assert [row["code"] for row in visible_candidates(rows)] == ["1234", "5678"]
