from unittest.mock import Mock

import requests

import monitor_candidates
import stocknote_candidate_view
import stocknote_market_status as market


def section(name, body):
    return f"""<h3>{name}</h3><table>
    <tr><th>指定年月日</th><th>銘柄名</th><th>コード</th></tr>
    {body}</table>"""


def test_parses_only_current_jpx_designations():
    markup = (
        section(market.STATUSES[0], "<tr><td>2026/10/13</td><td>A</td><td>４７１４</td></tr>")
        + section(market.STATUSES[1], '<tr><td colspan="3">該当銘柄はありません。</td></tr>')
        + section(market.STATUSES[2], "<tr><td>2026/12/02</td><td>B</td><td>123A</td></tr>")
        + section("指定履歴", "<tr><td>2025/11/01</td><td>C</td><td>4567</td></tr>")
    )
    assert market.parse_market_restrictions(markup) == {
        "4714": market.STATUSES[0], "123A": market.STATUSES[2],
    }


def test_invalid_update_preserves_known_restrictions(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATUS_PATH", tmp_path / "jpx.json")
    market.save_market_restrictions({"4714": market.STATUSES[0]})
    response = Mock(content=b"<html>Temporary error</html>")
    monkeypatch.setattr(market.requests, "get", lambda *args, **kwargs: response)
    assert market.refresh_market_restrictions() == {"4714": market.STATUSES[0]}
    assert market.load_market_restrictions() == {"4714": market.STATUSES[0]}
    monkeypatch.setattr(market.requests, "get", Mock(side_effect=requests.Timeout))
    assert market.refresh_market_restrictions() == {"4714": market.STATUSES[0]}


def test_saved_buy_status_and_alert_are_overridden_without_removing_the_record(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATUS_PATH", tmp_path / "jpx.json")
    monkeypatch.setattr(monitor_candidates, "MA5_NOTICE_PATH", tmp_path / "notices.json")
    market.save_market_restrictions({"4714": market.STATUSES[0]})
    saved = {"code": "4714", "name": "リソー教育グループ", "bb_buy_signal": True,
             "buy_eligible": True, "entry_rule_version": monitor_candidates.ENTRY_RULE_VERSION,
             "average_turnover_20d": 100_000_000,
             "ma5_bar_time": "2026-12-03", "price": 293}
    assert stocknote_candidate_view.visible_candidates([saved]) == [saved]
    assert stocknote_candidate_view.candidate_status(saved) == "買い対象外：監理銘柄（確認中）"
    assert stocknote_candidate_view.candidate_status(dict(saved, code="9007")) == "買い"
    assert monitor_candidates.ma5_buy_events([saved]) == []
    assert not monitor_candidates.MA5_NOTICE_PATH.exists()
