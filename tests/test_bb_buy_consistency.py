"""Regression coverage for the daily BB signal across UI, scan and storage."""
import ast
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import morning_scan
import monitor_candidates
import stocknote_technicals as technicals
import stocknote_decline_counter as declines
import stocknote_short as shorts
import stocknote_tracking as tracking
import stocknote_liquidity as liquidity
from stocknote_candidate_view import candidate_status


def prices():
    close = np.linspace(100, 150, 260)
    close[-6:] = [150, 149, 148, 145, 144, 145]
    frame = pd.DataFrame({"Close": close}, index=pd.bdate_range("2025-01-01", periods=260))
    frame["Open"] = frame["Close"] - 0.1
    frame["High"] = frame["Close"] + 0.5
    frame["Low"] = frame["Close"] - 0.5
    frame.loc[frame.index[-2], "Low"] = 138
    frame["Volume"] = 1_000_000
    return frame


def ui_function():
    # Load the real calculation without running Streamlit/network side effects.
    source = Path("pages/1_統合スキャナー.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"rsi14", "technical_scores"}]
    namespace = {"pd": pd, "np": np, **vars(declines)}
    namespace.update({"MIN_SHORT_MA75_DISTANCE_PCT": shorts.MIN_SHORT_MA75_DISTANCE_PCT,
                      "daily_trend_context": technicals.daily_trend_context,
                      "quarterly_strength_context": lambda _: None,
                      "calculate_technical_snapshot": technicals.calculate,
                      "average_daily_turnover": liquidity.average_daily_turnover,
                      "buy_liquidity_issue": liquidity.buy_liquidity_issue,
                      "baseline_pullback_zone": technicals.baseline_pullback_zone})
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "scanner_calculation", "exec"), namespace)
    return namespace["technical_scores"]


def test_bb_touch_rebound_is_buy_without_quarterly_history_or_ma5_cross():
    frame = prices()
    assert technicals.daily_trend_context(frame)["buy_eligible"]
    daily = morning_scan.score_one("1234", "テスト", hist=frame)
    assert daily is not None and daily["bb_buy_signal"]
    ui = ui_function()("1234", "テスト", frame)
    assert ui["BB下限到達"]
    assert not ui["四半期足適合"]
    assert not ui["5日線上抜け"]
    assert ui["買い対象"] and ui["買いサイン"]
    calculated = technicals.calculate("1234", "テスト", frame)
    assert calculated["bb_buy_signal"]


def test_upward_ma5_cross_without_bb_touch_is_not_buy():
    frame = prices()
    frame["Low"] = frame["Close"] - 0.1
    # Remove the setup entirely; the final close rises but no band was touched.
    frame["Close"] = np.linspace(100, 150, len(frame))
    frame["Low"] = frame["Close"] - 0.1
    frame["High"] = frame["Close"] + 0.2
    assert morning_scan.score_one("1234", "テスト", hist=frame) is None
    assert not technicals.calculate("1234", "テスト", frame)["bb_buy_signal"]
    assert not ui_function()("1234", "テスト", frame)["買いサイン"]


def test_thin_or_unknown_turnover_is_not_buy_in_any_bb_path():
    for volume in (1_000, float("nan")):
        frame = prices().assign(Volume=volume)
        watch = []
        assert morning_scan.score_one("8025", "ツカモト", hist=frame, watch_rows=watch) is None
        assert any("売買代金" in reason for row in watch for reason in row["pending"])
        assert not technicals.calculate("8025", "ツカモト", frame)["bb_buy_signal"]
        ui = ui_function()("8025", "ツカモト", frame)
        assert not ui["買いサイン"] and ui["BB下限到達"]


def test_daily_monitor_does_not_require_quarterly_pass(monkeypatch):
    monkeypatch.setattr(technicals.yf, "download", lambda *a, **kw: prices())
    monkeypatch.setattr(technicals, "quarterly_strength_context", lambda _: None)
    result = technicals.download_and_calculate("1234")
    assert result["buy_eligible"] and result["bb_buy_signal"]
    assert not result["quarterly_qualified"]


def test_buy_label_cannot_be_created_by_score_or_ma5_alone():
    row = {"bb_buy_signal": True, "buy_eligible": True, "ma5_cross_up": False,
           "average_turnover_20d": 100_000_000}
    assert candidate_status(row) == "買い"
    assert tracking.classify(row) == "買い"
    rejected = {**row, "bb_buy_signal": False, "ma5_cross_up": True, "score": 100}
    assert candidate_status(rejected) == "監視"
    assert tracking.classify(rejected) != "買い"
    thin = dict(row, average_turnover_20d=2_798_325)
    assert candidate_status(thin) == "監視：20日平均売買代金1億円未満"
    assert tracking.classify(thin) == "監視継続"


def test_monitor_bb_signal_is_deduplicated_without_ma5_cross(tmp_path):
    row = {"code": "1234", "name": "テスト", "price": 145,
           "entry_rule_version": monitor_candidates.ENTRY_RULE_VERSION,
           "buy_eligible": True, "bb_buy_signal": True, "ma5_cross_up": False,
           "average_turnover_20d": 100_000_000,
           "ma5_bar_time": "2026-12-02"}
    with patch.object(monitor_candidates, "MA5_NOTICE_PATH", tmp_path / "state.json"):
        assert len(monitor_candidates.ma5_buy_events([row])) == 1
        assert monitor_candidates.ma5_buy_events([row]) == []


def test_buy_message_has_only_clear_buy_rows():
    message = morning_scan.build_discord_message(
        [{"code": "6758", "name": "ソニー", "price": 4091, "average_turnover_20d": 78_032_299_220},
         {"code": "8025", "name": "ツカモト", "price": 1464, "average_turnover_20d": 2_798_325},
         {"code": "1234", "name": "未取得", "price": 145}], 3689,
        now="2026/12/03 05:00")
    assert "買い 6758 ソニー" in message
    assert "8025" not in message and "1234" not in message
    assert "1億円以上" in message
    assert "候補" not in message and "監視" not in message and "検討" not in message
