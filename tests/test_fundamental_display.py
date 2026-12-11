from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import streamlit as st
import yfinance as yf
from streamlit.testing.v1 import AppTest

import stocknote_candidate_chart
import stocknote_daily_buy
import stocknote_fundamentals
import stocknote_tracking
import stocknote_universe


SCANNER = Path(__file__).resolve().parents[1] / "pages" / "1_統合スキャナー.py"
SESSION = "2026-12-09"


def test_scanner_shows_fundamentals_on_selection_and_keeps_watch_prices_consistent(monkeypatch):
    watch = {"code": "9007", "name": "小田急電鉄", "current_price": 1752, "first_price": 1772}
    saved = pd.DataFrame({"コード": ["8331"], "銘柄名": ["千葉銀行"]})
    monkeypatch.setattr(stocknote_tracking, "load_active", lambda: [watch])
    monkeypatch.setattr(stocknote_universe, "load_universe", lambda: (saved, {}))
    monkeypatch.setattr(stocknote_daily_buy, "latest_confirmed_session", lambda: SESSION)
    monkeypatch.setattr(stocknote_candidate_chart, "load_daily_prices", lambda code, session: pd.DataFrame())
    close = pd.DataFrame({"Close": [1774.5]}, index=pd.to_datetime([SESSION]))
    monkeypatch.setattr(yf, "download", lambda *args, **kwargs: close)

    calls = []

    def fundamentals(code, *, include_annual_dividend):
        assert include_annual_dividend
        calls.append(code)
        if code == "8331":
            return {"per": 15.25, "pbr": 1.07, "roe": 0.083, "div": 0.031,
                    "sources": {"per": "Yahoo Finance"}, "score": 62.0,
                    "comment": "PBR低め・配当3%以上", "annual_dividend": 55.0}
        return {"score": 50.0, "available": 0}

    monkeypatch.setattr(stocknote_fundamentals, "get_fundamentals", fundamentals)
    st.cache_data.clear()
    try:
        app = AppTest.from_file(str(SCANNER), default_timeout=20).run()
        assert not app.exception
        assert calls == []
        assert app.selectbox(key="scanner_fundamental_code").options == ["8331 千葉銀行", "9007 小田急電鉄"]
        assert any(metric.value == "¥1,774.5" and metric.label.startswith("確定終値") for metric in app.metric)
        assert any("CSVを登録・差し替え" in uploader.proto.label for uploader in app.get("file_uploader"))

        app.selectbox(key="scanner_fundamental_code").select("8331").run()
        assert not app.exception
        assert calls == ["8331"]
        rows = next(table.value for table in app.dataframe if "指標" in table.value).set_index("指標")
        assert len(rows) == 8
        assert rows.loc["PER"].tolist() == ["15.25倍", "標準", "Yahoo Finance"]
        assert rows.loc["ROE", "数値"] == "8.3%"
        assert rows.loc["配当利回り", "数値"] == "3.1%"
        assert rows.loc["直近1年の配当（1株）", "数値"] == "55.00円"
        assert rows.loc["自己資本比率", "数値"] == "データなし"
        assert rows.loc["PBR", "判定"] == "低め"
        assert any(m.label == "ファンダメンタルスコア" and m.value == "62.0 / 100" for m in app.metric)
        assert any("評価理由：PBR低め・配当3%以上" in item.value for item in app.markdown)
        assert any("取得済み：4/7項目" in item.value for item in app.caption)
        assert any("2026-11-10 ～ 2027-01-29" in item.value for item in app.markdown)

        app.selectbox(key="scanner_fundamental_code").select("9007").run()
        assert not app.exception
        assert calls == ["8331", "9007"]
        assert any("財務指標を取得できませんでした" in item.value for item in app.warning)
        assert any(m.label == "ファンダメンタルスコア" and m.value == "評価なし" for m in app.metric)
        rows = next(table.value for table in app.dataframe if "指標" in table.value)
        assert set(rows["数値"]) == {"データなし"}
        assert any("2026-05-14 ～ 2026-12-31" in item.value for item in app.markdown)
    finally:
        st.cache_data.clear()


def test_annual_dividend_uses_only_the_last_year_of_paid_dividends(monkeypatch):
    now = pd.Timestamp.now(tz="Asia/Tokyo").normalize()
    dates = [now + pd.DateOffset(months=n) for n in (-13, -8, -2, 2)]
    ticker = SimpleNamespace(
        info={"dividendYield": 3.1, "currentPrice": 1800, "marketCap": 1000, "sharesOutstanding": 100},
        balance_sheet=pd.DataFrame(), financials=pd.DataFrame(), quarterly_financials=pd.DataFrame(),
        fast_info={}, dividends=pd.Series([18, 20, 25, 28], index=dates),
    )
    monkeypatch.setattr(yf, "Ticker", lambda symbol: ticker)
    result = stocknote_fundamentals.get_fundamentals("9007", include_annual_dividend=True)
    assert result["annual_dividend"] == 45
    assert result["div"] == 0.031
    assert result["score"] == 55.0
    assert result["available"] == 1


def test_an_unregistered_buyback_is_not_reported_as_absent():
    script = 'from stocknote_detail import render_buyback_disclosure; render_buyback_disclosure("0000")'
    app = AppTest.from_string(script).run()
    assert not app.exception
    assert any("取得期間は未確認" in item.value for item in app.caption)
