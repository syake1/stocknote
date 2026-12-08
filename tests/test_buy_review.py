import numpy as np
import pandas as pd
import pytest
import morning_scan
import stocknote_technicals as technicals
import stocknote_tracking as tracking


def history():
    return pd.DataFrame({"Close": np.arange(100., 125.),
                         "Low": np.arange(99., 124.), "Volume": 10000.})


def test_rsi_rising_and_flat_prices_match_shared_calculation():
    for close, expected in [(pd.Series(np.arange(30.)), 100),
                            (pd.Series([100.] * 30), 50)]:
        assert morning_scan.rsi14(close).iloc[-1] == expected
        pd.testing.assert_series_equal(morning_scan.rsi14(close), technicals.rsi14(close))


def test_risk_references_use_observed_low_and_average_turnover():
    result = technicals.buy_review_context(history())
    assert result["recent_low"] == 119
    assert result["recent_low_distance_pct"] == pytest.approx((1 - 119 / 124) * 100)
    assert result["average_turnover_20d"] == pytest.approx(114.5 * 10000)
    assert "概算" in result["liquidity_note"]


def test_missing_volume_is_reported_as_unknown():
    result = technicals.buy_review_context(history().drop(columns="Volume"))
    assert "average_turnover_20d" not in result
    assert "未確認" in result["liquidity_note"]


def test_quality_review_reaches_candidates_beyond_old_pool(monkeypatch):
    monkeypatch.setattr(morning_scan, "TOP_N", 1)
    results = [{"code": f"A{i}", "score": 99} for i in range(20)]
    results.append({"code": "B", "score": 90})
    fundamentals = {f"A{i}": {"score": 0, "available": 5} for i in range(20)}
    fundamentals["B"] = {"score": 80, "available": 5}
    assert [r["code"] for r in morning_scan.select_buy_candidates(results, fundamentals)] == ["B"]


def test_saved_buy_retains_reason_and_risk_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "DAILY_BUY_PATH", tmp_path / "buys.json")
    row = {"code": "1234", "name": "テスト", "price": 124,
           "bb_buy_signal": True, **technicals.buy_review_context(history())}
    assert tracking.save_daily_buy("2026-12-07", [row], 1, 1)
    saved = tracking.load_daily_buy()["rows"][0]
    assert saved["buy_reason"] == row["buy_reason"]
    assert saved["recent_low"] == 119
    message = morning_scan.build_discord_message([row], 1)
    assert "根拠：" in message and "直近5日安値" in message
