from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import morning_scan
import stocknote_tracking
import stocknote_universe


SCANNER = Path(__file__).resolve().parents[1] / "pages" / "1_統合スキャナー.py"


def test_all_jpx_codes_reach_the_scheduled_daily_history_batches(monkeypatch):
    frame = stocknote_universe.load_jpx_universe()
    items = list(frame[["コード", "銘柄名"]].itertuples(index=False, name=None))
    calls = []
    dates = pd.date_range("2026-12-08", periods=2)

    def download(tickers, **kwargs):
        assert kwargs["period"] == "14mo"
        assert kwargs["interval"] == "1d" and not kwargs["auto_adjust"]
        assert kwargs["threads"] == 8 and kwargs["group_by"] == "ticker"
        calls.append(tickers)
        return pd.DataFrame({(ticker, "Close"): [100, 101] for ticker in tickers}, index=dates)

    monkeypatch.setattr(morning_scan.yf, "download", download)
    histories = list(morning_scan.iter_daily_histories(items))
    assert len(histories) == 3689 and len(calls) == 74
    assert all(1 <= len(tickers) <= 50 for tickers in calls)
    assert [(code, name) for code, name, _ in histories] == items
    assert all(hist["Close"].tolist() == [100, 101] for _, _, hist in histories)


def test_the_batch_does_not_copy_another_tickers_bars_or_keep_padding(monkeypatch):
    monkeypatch.setattr(morning_scan, "DAILY_HISTORY_BATCH_SIZE", 3)
    dates = pd.date_range("2026-12-08", periods=2)
    histories = pd.DataFrame({("Close", "9007.T"): [1752.0, float("nan")],
                              ("Close", "8331.T"): [2400.0, 2450.0]}, index=dates)
    monkeypatch.setattr(morning_scan.yf, "download", lambda *a, **kw: histories)
    items = [("9007", "A"), ("8331", "B"), ("285A", "C")]
    result = {code: h for code, _, h in morning_scan.iter_daily_histories(items)}
    assert result["9007"].index.tolist() == [dates[0]]
    assert result["8331"]["Close"].tolist() == [2400.0, 2450.0]
    assert result["285A"].empty


def test_scanner_replaces_the_old_session_default_with_the_full_jpx_list(monkeypatch):
    monkeypatch.setattr(stocknote_universe, "load_universe", lambda: (None, None))
    monkeypatch.setattr(stocknote_tracking, "load_active", lambda: [])
    app = AppTest.from_file(str(SCANNER), default_timeout=25)
    app.session_state["universe_storage_version"] = 1
    app.session_state["universe"] = pd.DataFrame({"コード": ["9007"], "銘柄名": ["小田急電鉄"]})
    app.session_state["use_jpx_universe"] = False
    app.run()
    assert not app.exception
    assert app.toggle(key="use_jpx_universe").value is True
    assert any("東証全33業種 3,689銘柄" in item.value for item in app.success)
    assert all("保存済み母集団" not in item.value for item in app.success)
