import numpy as np
import pandas as pd

from all_market_surge_scan import build_discord_message
from stocknote_surge import (
    historical_market_order_events,
    market_order_decision,
    parse_jpx_universe,
    rank_surge_candidates,
    summarize_market_order_backtest,
    surge_snapshot,
    verified_morning_threshold,
)


def history_with_surge(periods=100):
    index = pd.bdate_range("2026-01-05", periods=periods)
    base = np.linspace(900.0, 1000.0, periods)
    close = pd.Series(base, index=index)
    close.iloc[-6:-1] = [982.0, 984.0, 986.0, 987.0, 988.0]
    close.iloc[-1] = 1005.0
    open_ = close.shift(1).fillna(close.iloc[0])
    high = np.maximum(open_.to_numpy(), close.to_numpy()) + 8.0
    low = np.minimum(open_.to_numpy(), close.to_numpy()) - 5.0
    volume = np.full(periods, 100_000.0)
    volume[-1] = 260_000.0
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def history_before_surge():
    history = history_with_surge()
    history["Close"] = 1000.0
    history.loc[history.index[-6:], "Close"] = [1008, 996, 1001, 999, 998, 1002]
    history["Open"] = history["Close"].shift(1, fill_value=1000)
    history["High"] = history[["Open", "Close"]].max(axis=1) + 2
    history["Low"] = history[["Open", "Close"]].min(axis=1) - 2
    history["Volume"] = 100_000
    history.loc[history.index[-1], "Volume"] = 135_000
    return history


def test_pre_surge_detects_fresh_activity_without_promoting_to_market_order():
    history = history_before_surge()
    snapshot = surge_snapshot("130A", "成長社", "", "情報", history, now="2026-06-01")
    assert snapshot["先回り監視"] is True
    assert snapshot["初動条件"] is False
    assert snapshot["直近5日高値"] == 1010
    ranked = rank_surge_candidates([snapshot], verified_threshold=60)
    assert ranked.iloc[0]["判定"] == "監視"

    beyond_high = history.copy()
    beyond_high.loc[history.index[-1], "High"] = 1011
    assert not surge_snapshot("130A", "", "", "", beyond_high, now="2026-06-01")["先回り監視"]

    without_volume = history.copy()
    without_volume.loc[history.index[-1], "Volume"] = 100_000
    assert not surge_snapshot("130A", "", "", "", without_volume, now="2026-06-01")["先回り監視"]

    forming = surge_snapshot("130A", "", "", "", history, now=history.index[-1] + pd.Timedelta(hours=14))
    assert not forming["先回り監視"]
    assert forming["判定日"] != snapshot["判定日"]


def test_pre_surge_not_repeated_and_historical_hits_use_next_open():
    history = history_before_surge()
    future_index = pd.bdate_range(history.index[-1] + pd.offsets.BDay(), periods=5)
    future = pd.DataFrame({
        "Open": [1005, 1004, 1004, 1004, 1004],
        "High": [1007, 1008, 1056, 1008, 1008],
        "Low": [1000] * 5,
        "Close": [1004] * 5,
        "Volume": [135_000, 100_000, 100_000, 100_000, 100_000],
    }, index=future_index)
    extended = pd.concat([history, future])
    next_bar = surge_snapshot("130A", "", "", "", extended.iloc[:-4], now="2026-06-01")
    assert not next_bar["先回り監視"]
    early_events = []
    historical_market_order_events("130A", extended.iloc[:-1], now="2026-06-01", early_events=early_events)
    assert early_events == []
    historical_market_order_events("130A", extended, now="2026-06-01", early_events=early_events)
    assert early_events == [(False, True)]


def test_prioritizes_pre_surge_watch_but_omits_stale_bars():
    history = history_before_surge()
    early = surge_snapshot("130A", "先行社", "", "情報", history, now="2026-06-01")
    normal = dict(early, コード="1234", 初動条件=True, 基礎点=98, 先回り監視=False)
    stale = dict(early, コード="9999", 判定日="2026/01/01", 先回り点=100)
    ranked = rank_surge_candidates([normal, stale, early])
    assert ranked["コード"].tolist() == ["130A", "1234"]

    message = build_discord_message(
        ranked, pd.DataFrame(), None, 3, 0,
        early_events=[(False, True), (False, False)], signal_date=early["判定日"],
    )
    assert message.index("先回り監視（高値更新前") < message.index("朝成バックテスト")
    assert f"判定に使った日足: {early['判定日']}" in message
    assert "直近5日高値 ¥1,010.0" in message
    assert "5営業日以内 50.0%" in message
    assert "成行買いサインは出さず" in message


def test_parse_jpx_universe_keeps_domestic_operating_markets():
    source = pd.DataFrame(
        {
            "コード": ["130A", "7203", "1306", "94325"],
            "銘柄名": ["成長社", "トヨタ", "ETF", "種類株"],
            "市場・商品区分": [
                "グロース（内国株式）",
                "プライム（内国株式）",
                "ETF・ETN",
                "プライム（内国株式）",
            ],
            "33業種区分": ["情報・通信業", "輸送用機器", "-", "情報・通信業"],
        }
    )
    result = parse_jpx_universe(source)
    assert result["コード"].tolist() == ["130A", "7203"]


def test_surge_snapshot_identifies_liquid_initial_move():
    snapshot = surge_snapshot(
        "130A",
        "成長社",
        "グロース（内国株式）",
        "情報・通信業",
        history_with_surge(),
        now="2026-06-01 18:00+09:00",
    )
    assert snapshot is not None
    assert snapshot["初動条件"] is True
    assert snapshot["出来高倍率"] >= 2.0
    assert "出来高" in snapshot["理由"]


def test_surge_snapshot_excludes_four_percent_daily_jump():
    history = history_with_surge()
    previous_close = float(history["Close"].iloc[-2])
    history.iloc[-1, history.columns.get_loc("Close")] = previous_close * 1.0432
    history.iloc[-1, history.columns.get_loc("High")] = previous_close * 1.05
    history.iloc[-1, history.columns.get_loc("Low")] = previous_close * 0.995

    snapshot = surge_snapshot(
        "9042", "阪急阪神ＨＤ", "プライム（内国株式）", "陸運業",
        history, now="2026-06-01 18:00+09:00",
    )

    assert snapshot["前日比%"] >= 4.0
    assert snapshot["過熱"] is True
    assert snapshot["初動条件"] is False
    assert rank_surge_candidates([snapshot], verified_threshold=None).empty


def test_surge_snapshot_excludes_three_percent_ma5_extension():
    history = history_with_surge()
    close_column = history.columns.get_loc("Close")
    history.iloc[-5:, close_column] = [930.0, 940.0, 950.0, 988.0, 1017.0]
    history["Open"] = history["Close"].shift(1).fillna(history["Close"].iloc[0])
    history["High"] = np.maximum(history["Open"], history["Close"]) + 8.0
    history["Low"] = np.minimum(history["Open"], history["Close"]) - 5.0

    snapshot = surge_snapshot(
        "130A", "成長社", "グロース（内国株式）", "情報・通信業",
        history, now="2026-06-01 18:00+09:00",
    )

    assert snapshot["前日比%"] < 4.0
    assert snapshot["5日線乖離%"] >= 3.0
    assert snapshot["過熱"] is True
    assert snapshot["初動条件"] is False


def test_rank_requires_verified_backtest_for_morning_label():
    snapshot = surge_snapshot(
        "130A", "成長社", "グロース（内国株式）", "情報・通信業",
        history_with_surge(), now="2026-06-01 18:00+09:00",
    )
    snapshot["基礎点"] = 80.0
    unverified = rank_surge_candidates([snapshot], verified_threshold=None)
    verified = rank_surge_candidates([snapshot], verified_threshold=70)
    assert unverified.iloc[0]["判定"] == "監視"
    assert verified.iloc[0]["判定"] == "朝成候補"


def test_market_order_gap_guard():
    assert market_order_decision(102.9, 100.0)[0] == "成行条件内"
    assert market_order_decision(103.0, 100.0)[0] == "成行見送り"
    assert market_order_decision(94.0, 100.0)[0] == "急落気配のため成行見送り"


def test_backtest_threshold_needs_sample_and_edge():
    winning = [
        {
            "検証点": 75.0,
            "5日損益%": 2.0 if index % 10 < 6 else -1.0,
            "5日以内最大上昇%": 6.0 if index % 4 == 0 else 3.0,
            "5日最大DD%": -2.0,
        }
        for index in range(120)
    ]
    summary = summarize_market_order_backtest(winning)
    assert verified_morning_threshold(summary) == 75

    weak = pd.DataFrame([{
        "基準点": 75,
        "件数": 120,
        "5日勝率%": 50.0,
        "5日平均損益%": -0.1,
        "5日以内+5%到達率": 10.0,
    }])
    assert verified_morning_threshold(weak) is None


def test_historical_events_use_next_session_open():
    history = history_with_surge(140)
    history.iloc[-20:, history.columns.get_loc("Volume")] = 250_000.0
    history.iloc[-1, history.columns.get_loc("Volume")] = 500_000.0
    events = historical_market_order_events("130A", history, now="2027-01-01 18:00+09:00")
    for event in events:
        signal_index = history.index.get_loc(pd.Timestamp(event["シグナル日"]))
        assert event["成行価格"] == history.iloc[signal_index + 1]["Open"]


def test_discord_message_shows_watchlist_when_backtest_is_unverified():
    candidates = pd.DataFrame([
        {
            "コード": "4091",
            "銘柄名": "日本酸素ＨＤ",
            "業種": "化学",
            "判定": "監視",
            "急騰初動点": 93.7,
            "前日比%": 2.31,
            "5日線乖離%": 1.84,
            "出来高倍率": 3.8,
        },
        {
            "コード": "9201",
            "銘柄名": "日本航空",
            "業種": "空運業",
            "判定": "監視",
            "急騰初動点": 81.2,
            "前日比%": 1.85,
            "5日線乖離%": 1.12,
            "出来高倍率": 2.4,
        },
    ])
    summary = pd.DataFrame([{
        "基準点": 75,
        "件数": 609,
        "5日勝率%": 51.7,
        "5日平均損益%": 0.72,
        "5日以内+5%到達率": 34.0,
    }])

    message = build_discord_message(candidates, summary, None, 3686, 1)

    assert "東証全市場・急騰初動" in message
    assert "成行買いサインは出さず" in message
    assert "現在の最良: 75点 / 609件" in message
    assert "急騰前の初動監視" in message
    assert "4091 日本酸素ＨＤ" in message
    assert "9201 日本航空" in message
    assert "買いサインではありません" in message
    assert "買い：0銘柄（急騰初動ルール）" in message
    assert "監視銘柄" in message
    assert "買い検討候補" not in message
    assert "上昇確率や買い推奨を示すものではありません" in message
