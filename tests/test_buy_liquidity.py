import pandas as pd

from stocknote_liquidity import average_daily_turnover, buy_liquidity_issue


def test_one_hundred_million_is_the_inclusive_unrounded_cutoff():
    assert buy_liquidity_issue(100_000_000) is None
    assert buy_liquidity_issue(99_999_999) == "20日平均売買代金1億円未満"
    for value in (None, float("nan"), float("inf"), -1, ""):
        assert buy_liquidity_issue(value) == "売買代金未確認"


def test_turnover_is_average_daily_close_times_volume_with_20_valid_bars():
    bars = pd.DataFrame({"Close": [5] + [100] * 20, "Volume": [20] + [1_000_000] * 20})
    assert average_daily_turnover(bars) == 100_000_000
    assert average_daily_turnover(bars.tail(19)) is None
    bars["Volume"] = bars["Volume"].astype("Int64")
    bars.loc[10, "Volume"] = pd.NA
    assert average_daily_turnover(bars) is None
