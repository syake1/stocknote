"""Liquidity requirement for confirmed daily pullback buy signals."""

from math import isfinite

import numpy as np
import pandas as pd


MIN_BUY_AVERAGE_TURNOVER = 100_000_000
BUY_LIQUIDITY_MIN_LABEL = "20日平均の概算売買代金1億円以上"


def average_daily_turnover(history):
    if len(history) < 20 or not {"Close", "Volume"}.issubset(history.columns):
        return None
    recent = history.tail(20)
    prices = pd.to_numeric(recent["Close"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    volumes = pd.to_numeric(recent["Volume"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(prices).all() and (prices > 0).all()
            and np.isfinite(volumes).all() and (volumes >= 0).all()):
        return None
    value = float((prices * volumes).mean())
    return value if isfinite(value) else None


def buy_liquidity_issue(average):
    try:
        average = float(average)
    except (TypeError, ValueError):
        return "売買代金未確認"
    if not isfinite(average) or average < 0:
        return "売買代金未確認"
    if average < MIN_BUY_AVERAGE_TURNOVER:
        return "20日平均売買代金1億円未満"
    return None
