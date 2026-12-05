import numpy as np
import pandas as pd

from stocknote_sector_rotation import SECTOR_BASKETS, STOCK_NAMES, analyze_close_prices, rank_rotation_stocks, rotation_pullback_context
from stocknote_rotation_history import analyze_rotation_patterns, save_rotation_snapshot


def rebound_prices():
    values = np.linspace(100, 150, 260)
    values[-5:] = [147, 145, 144, 145, 146]
    return pd.Series(values, index=pd.bdate_range("2025-01-01", periods=260))


def test_resona_is_included_in_bank_analysis():
    assert "8308.T" in SECTOR_BASKETS["銀行"]
    assert STOCK_NAMES["8308"] == "りそなHD"


def sector(stock):
    return [{"業種・テーマ": "銀行", "判定": "循環買い", "5日%": 3.47,
             "資金流入点": 2, "銘柄候補": [stock]}]


def stock_context():
    return {"コード": "8306", "銘柄名": "銀行テスト", "現在値": 146,
            "1日%": 0.69, "5日%": -2.0, "20日%": 1.0,
            "20日線上": False, "5日線上抜け": False, "5日線乖離%": 0.4,
            **rotation_pullback_context(rebound_prices())}


def test_first_and_second_rebound_days_are_entries_without_new_ma5_cross():
    prices = rebound_prices()
    assert rotation_pullback_context(prices.iloc[:-1])["反発日数"] == 1
    assert rotation_pullback_context(prices.iloc[:-1])["循環押し目買い"]
    assert rotation_pullback_context(prices)["反発日数"] == 2
    ranked = rank_rotation_stocks(sector(stock_context()), market_score=55)
    assert ranked[0]["循環押し目買い"]
    assert ranked[0]["扱い"] == "循環押し目買い・反発2日目"
    assert ranked[0]["検証状態"] == "未検証"
    # Negative five-day return and MA20 below do not discard a genuine rebound.
    assert ranked[0]["5日%"] < 0


def test_no_buy_before_rebound_or_after_third_rising_close():
    prices = rebound_prices()
    assert not rotation_pullback_context(prices.iloc[:-2])["循環押し目買い"]
    third_day = pd.concat([prices, pd.Series([147], index=[prices.index[-1] + pd.offsets.BDay()])])
    assert not rotation_pullback_context(third_day)["循環押し目買い"]


def test_declining_long_trend_and_insufficient_history_do_not_buy():
    prices = rebound_prices()
    assert not rotation_pullback_context(prices.tail(100))["循環押し目買い"]
    falling = prices.copy()
    falling.iloc[:-5] = np.linspace(190, 150, 255)
    assert not rotation_pullback_context(falling)["循環押し目買い"]


def test_strong_sector_alone_and_overheating_cannot_create_entry():
    item = stock_context()
    item["循環押し目買い"] = False
    assert not rank_rotation_stocks(sector(item), 55)  # below MA20, no rebound
    item = stock_context()
    item["5日%"] = 8
    assert not rank_rotation_stocks(sector(item), 55)
    item = stock_context()
    assert not rank_rotation_stocks(sector(item), 30)[0]["循環押し目買い"]


def test_analysis_history_and_saved_snapshot_keep_rebound_reason(tmp_path):
    prices = rebound_prices()
    rows, _ = analyze_close_prices(pd.DataFrame({"8306.T": prices}), {"銀行": ["8306.T"]})
    assert rows[0]["銘柄候補"][0]["反発日数"] == 2
    ranked = rank_rotation_stocks(sector(stock_context()), 55)
    patterns = analyze_rotation_patterns(ranked, [], 55, "2026-01-01")
    assert patterns[0]["翌朝の扱い"] == "循環押し目買い・反発2日目"
    history = save_rotation_snapshot(patterns, "2026-01-01", tmp_path / "history.json")
    assert history[0]["candidates"][0]["rotation_buy"]
    assert history[0]["candidates"][0]["validation"] == "未検証"


def test_stale_bank_data_cannot_generate_today_rebound():
    prices = rebound_prices()
    stale = prices.copy()
    stale.iloc[-1] = np.nan
    rows, _ = analyze_close_prices(pd.DataFrame({"8306.T": stale, "8316.T": prices}),
                                   {"銀行": ["8306.T", "8316.T"]})
    assert [s["コード"] for s in rows[0]["銘柄候補"]] == ["8316"]


def test_discord_keeps_buy_reason_and_validation_state():
    from morning_scan import build_rotation_discord_message
    items = rank_rotation_stocks(sector(stock_context()), 55)
    message = build_rotation_discord_message(sector(stock_context()), items, "2026/12/01 18:23")
    assert "循環押し目買い・反発2日目" in message
    assert "BB下側接近後" in message
    assert "検証：未検証" in message
    assert "ニュース材料：未連携" in message
