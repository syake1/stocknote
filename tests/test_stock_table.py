from types import SimpleNamespace

import streamlit as st
from streamlit.testing.v1 import AppTest

import stocknote_candidate_chart
from stocknote_stock_table import stock_from_row


SCRIPT = '''
from stocknote_stock_table import render_stock_chart_table
render_stock_chart_table([{"コード": "9007", "銘柄名": "小田急電鉄"},
                          {"コード": "285A", "銘柄名": "キオクシア"}], key="watch")
render_stock_chart_table([{"銘柄": "9007 小田急電鉄"}], key="buy")
'''


def test_stock_identity_accepts_saved_codes_and_ticker_columns():
    assert stock_from_row({"ticker": "9007.T"}) == {"code": "9007", "name": ""}
    assert stock_from_row({"銘柄": "285A キオクシア"}) == {"code": "285A", "name": "キオクシア"}
    assert stock_from_row({"コード": float("nan"), "code": 9007.0})["code"] == "9007"
    assert stock_from_row({"コード": "broken/path"}) is None


def test_stock_picker_opens_only_the_selected_chart_in_each_table(monkeypatch):
    calls = []
    monkeypatch.setattr(stocknote_candidate_chart, "render_daily_chart",
                        lambda stock, *, key: calls.append((stock["code"], key)))
    app = AppTest.from_string(SCRIPT, default_timeout=15).run()
    assert not app.exception
    assert calls == []
    app.selectbox(key="watch_chart_stock").select("285A").run()
    assert not app.exception
    assert calls == [("285A", "watch_daily_chart")]
    calls.clear()
    app.selectbox(key="buy_chart_stock").select("9007").run()
    assert not app.exception
    assert calls == [("285A", "watch_daily_chart"), ("9007", "buy_daily_chart")]


def test_clicking_the_stock_name_cell_updates_the_chart(monkeypatch):
    calls = []
    selections = {"watch": {}, "buy": {}}

    def dataframe(data, *, key, selection_mode, **kwargs):
        assert set(selection_mode) == {"single-cell", "single-row"}
        return SimpleNamespace(selection=selections[key])

    monkeypatch.setattr(st, "dataframe", dataframe)
    monkeypatch.setattr(stocknote_candidate_chart, "render_daily_chart",
                        lambda stock, *, key: calls.append((stock["code"], key)))
    app = AppTest.from_string(SCRIPT, default_timeout=15).run()
    selections["watch"] = {"cells": [(1, "銘柄名")]}
    app.run()
    assert not app.exception
    assert calls == [("285A", "watch_daily_chart")]
    assert app.selectbox(key="watch_chart_stock").value == "285A"
