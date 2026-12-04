from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

import stocknote_surge
import stocknote_surge_view as view
import stocknote_tracking
import stocknote_universe


APP = Path(__file__).resolve().parents[1] / "app.py"
SCRIPT = "from stocknote_surge_view import render_saved_surge_candidates\nrender_saved_surge_candidates()"


def saved_rows():
    return pd.DataFrame([
        {"コード": "130A", "銘柄名": "買いテスト", "判定": "朝成候補",
         "判定日": "2026/11/27", "終値": 1000.0, "前日終値": 970.0},
        {"コード": "2809", "銘柄名": "監視テスト", "判定": "監視",
         "判定日": "2026/11/27", "先回り監視": True, "直近5日高値": 1020.0},
        {"コード": "5192", "銘柄名": "三ツ星ベルト", "判定": "監視",
         "判定日": "2026/11/27", "先回り監視": False},
    ])


def set_saved_scan(monkeypatch, rows, *, passed, hours_ago=0):
    updated = pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(hours=hours_ago)
    monkeypatch.setattr(view, "load_surge_candidates", lambda: (
        rows, {"updated_at": updated.isoformat(), "verification_passed": passed},
    ))


def test_scanner_shows_only_buys_without_csv_or_manual_scan(monkeypatch):
    set_saved_scan(monkeypatch, saved_rows(), passed=True)
    monkeypatch.setattr(stocknote_tracking, "load_active", lambda: [])
    monkeypatch.setattr(stocknote_universe, "load_universe", lambda: (None, None))

    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.switch_page("pages/1_統合スキャナー.py").run()
    assert not app.exception
    assert app.header[0].value == "朝成買い候補（1銘柄）"
    assert [frame.value["コード"].tolist() for frame in app.dataframe] == [["130A"]]
    assert app.session_state["scan_results"] is None
    assert len(app.get("plotly_chart")) == 0

    price = next(widget for widget in app.number_input if widget.label == "SBIの寄り付き気配値")
    price.set_value(1029).run()
    assert not app.exception
    assert any("気配ギャップ +2.90%" in item.value for item in app.markdown)


def test_unverified_scan_hides_all_saved_candidates(monkeypatch):
    set_saved_scan(monkeypatch, saved_rows(), passed=False)
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert app.header[0].value == "朝成買い候補（0銘柄）"
    assert not app.dataframe
    assert not app.expander
    assert not app.number_input


def test_stale_buys_do_not_appear(monkeypatch):
    set_saved_scan(monkeypatch, saved_rows(), passed=True, hours_ago=48)
    app = AppTest.from_string(SCRIPT).run()
    assert not app.exception
    assert app.header[0].value == "朝成買い候補（0銘柄）"
    assert not app.dataframe
    assert not app.expander
    assert not app.number_input


def test_clicking_stock_passes_the_selected_code_to_chart(monkeypatch):
    calls = []
    monkeypatch.setattr(
        view.st, "dataframe", lambda *args, **kwargs: SimpleNamespace(selection={"cells": [(1, "銘柄名")]}),
    )
    monkeypatch.setattr(view, "render_daily_chart", lambda candidate, **kwargs: calls.append(candidate))
    view._show_stocks(saved_rows(), "test")
    assert calls == [{"code": "2809", "name": "監視テスト"}]


def test_empty_candidate_csv_preserves_the_latest_scan_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(stocknote_surge, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(stocknote_surge, "SURGE_PATH", tmp_path / "candidates.csv")
    monkeypatch.setattr(stocknote_surge, "SURGE_META_PATH", tmp_path / "meta.json")
    stocknote_surge.save_surge_candidates(pd.DataFrame(), scanned=10)
    rows, meta = stocknote_surge.load_surge_candidates()
    assert rows.empty
    assert meta["scanned"] == 10
