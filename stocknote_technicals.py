"""Technical calculations shared by the scheduled Stocknote jobs."""
import numpy as np
import pandas as pd
import yfinance as yf

from stocknote_decline_counter import completed_daily_history
from stocknote_liquidity import average_daily_turnover, buy_liquidity_issue


# Incremented when the scanner and shared quarterly analysis must redeploy together.
QUARTERLY_STRENGTH_VERSION = 1
SELECTION_BASELINE_DATE = "2026-10-09"


def rsi14(close):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    value = 100 - 100 / (1 + rs)
    value = value.mask((loss == 0) & (gain > 0), 100.0)
    value = value.mask((loss == 0) & (gain == 0), 50.0)
    return value.fillna(50)


def baseline_pullback_zone(
    rsi, price, ma25, bb_position, ma75_touched, ma75,
    bb_lower_touched=False,
):
    """Return True at an actual lower-Bollinger-band contrarian entry zone.

    MA75/MA200 direction is checked by daily_trend_context. The entry itself
    is intentionally early: an actual lower-band touch is required, while an
    MA75 touch or a rebound candle is not.
    """
    values = (rsi, price, ma25, bb_position)
    if any(value is None or not np.isfinite(float(value)) for value in values):
        return False
    return bool(
        float(rsi) <= 45.0
        and float(price) <= float(ma25)
        and float(bb_position) <= -0.5
        and bool(bb_lower_touched)
    )


def buy_review_context(hist):
    """Observed risk references; these are not stops or validated entry gates."""
    frame = hist.copy(deep=False)
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = frame.columns.get_level_values(0)
    result = {"buy_reason": "75日・200日線が横ばい以上、雲の上、BB下限到達後の反発"}
    close = pd.to_numeric(frame["Close"], errors="coerce")
    price = float(close.iloc[-1])
    if "Low" in frame:
        lows = pd.to_numeric(frame["Low"].tail(5), errors="coerce")
        if len(lows) == 5 and np.isfinite(lows).all() and (lows > 0).all() and price > 0:
            floor = float(lows.min())
            if floor <= price:
                result.update(recent_low=floor, recent_low_distance_pct=(1 - floor / price) * 100)
    # Approximate turnover from daily closing prices, not actual traded value.
    result["liquidity_note"] = "売買代金データ未確認"
    turnover = average_daily_turnover(completed_daily_history(frame.tail(22)))
    result["average_turnover_20d"] = turnover
    if turnover is not None:
        result["liquidity_note"] = f"20日平均概算売買代金 {turnover / 1e8:.2f}億円"
    return result


def daily_trend_context(hist):
    """Return the daily uptrend/pullback gate used by every buy decision."""
    if hist is None or hist.empty:
        return None
    frame = hist.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    if not {"Close", "High", "Low"}.issubset(frame.columns):
        return None
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(close) < 205:
        return None
    high = pd.to_numeric(frame.loc[close.index, "High"], errors="coerce")
    low = pd.to_numeric(frame.loc[close.index, "Low"], errors="coerce")
    ma75, ma200 = close.rolling(75).mean(), close.rolling(200).mean()
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    values = (ma75.iloc[-1], ma75.iloc[-6], ma200.iloc[-1], ma200.iloc[-6],
              tenkan.iloc[-1], kijun.iloc[-1], span_a.iloc[-1], span_b.iloc[-1])
    if any(pd.isna(x) for x in values):
        return None
    px = float(close.iloc[-1])
    cloud_top, cloud_bottom = max(float(span_a.iloc[-1]), float(span_b.iloc[-1])), min(float(span_a.iloc[-1]), float(span_b.iloc[-1]))
    cloud_position = "雲の上" if px > cloud_top else "雲の下" if px < cloud_bottom else "雲の中"
    ma75_up = float(ma75.iloc[-1]) >= float(ma75.iloc[-6])
    ma200_up = float(ma200.iloc[-1]) >= float(ma200.iloc[-6])
    tenkan_above = float(tenkan.iloc[-1]) > float(kijun.iloc[-1])
    tenkan_cross = bool(tenkan.iloc[-2] <= kijun.iloc[-2] and tenkan.iloc[-1] > kijun.iloc[-1])
    tenkan_cross_down = bool(tenkan.iloc[-2] >= kijun.iloc[-2] and tenkan.iloc[-1] < kijun.iloc[-1])
    chikou_confirmed = px > float(close.iloc[-27])
    eligible = bool(cloud_position == "雲の上" and ma75_up and ma200_up and px >= float(ma200.iloc[-1]))
    short_eligible = bool(cloud_position == "雲の下" and not ma75_up and not ma200_up
                          and px <= float(ma200.iloc[-1]))
    if cloud_position == "雲の下":
        reason = "一目均衡表の雲の下"
    elif cloud_position == "雲の中":
        reason = "一目均衡表の雲の中（監視のみ）"
    elif not ma75_up or not ma200_up:
        reason = "75日線または200日線が下向き"
    elif px < float(ma200.iloc[-1]):
        reason = "株価が200日線より下"
    else:
        reason = "上昇基調の押し目対象"
    return {
        "cloud_top": cloud_top, "cloud_bottom": cloud_bottom,
        "cloud_position": cloud_position, "tenkan": float(tenkan.iloc[-1]),
        "kijun": float(kijun.iloc[-1]), "tenkan_above_kijun": tenkan_above,
        "tenkan_cross_up": tenkan_cross, "tenkan_cross_down": tenkan_cross_down,
        "chikou_confirmed": chikou_confirmed,
        "ma75_up": ma75_up, "ma200_up": ma200_up,
        "buy_eligible": eligible, "short_eligible": short_eligible,
        "trend_reason": reason,
    }


def quarterly_strength_context(hist, now=None):
    """Score a clean multi-year uptrend using confirmed quarterly candles.

    Quarterly RSI is reported but never used as a negative condition.  A high
    RSI accompanied by rising candles, moving averages and MACD is treated as
    trend strength.  The current unfinished quarter is excluded from the
    score because its candle can still change before quarter-end.
    """
    if hist is None or hist.empty:
        return None
    frame = hist.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(frame.columns):
        return None
    for column in required | ({"Volume"} if "Volume" in frame else set()):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    aggregation = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in frame:
        aggregation["Volume"] = "sum"
    quarterly = frame.resample("QE-DEC").agg(aggregation).dropna(subset=list(required))
    monthly = frame.resample("ME").agg(aggregation).dropna(subset=list(required))
    if quarterly.empty:
        return None
    reference = pd.Timestamp(now) if now is not None else pd.Timestamp.now()
    if quarterly.index[-1].to_period("Q") == reference.to_period("Q"):
        forming = quarterly.iloc[-1].copy()
        confirmed = quarterly.iloc[:-1].copy()
    else:
        forming = None
        confirmed = quarterly.copy()
    if len(confirmed) < 14:
        return None

    close, high, low, open_ = (confirmed[c] for c in ("Close", "High", "Low", "Open"))
    ma4, ma8, ma12 = close.rolling(4).mean(), close.rolling(8).mean(), close.rolling(12).mean()
    macd = close.ewm(span=4, adjust=False).mean() - close.ewm(span=8, adjust=False).mean()
    signal = macd.ewm(span=3, adjust=False).mean()
    quarter_rsi = float(rsi14(close).iloc[-1])
    recent = confirmed.tail(4)
    close_rises = int((recent["Close"].diff().dropna() > 0).sum())
    high_rises = int((recent["High"].diff().dropna() > 0).sum())
    low_rises = int((recent["Low"].diff().dropna() > 0).sum())
    bullish = int((recent["Close"] >= recent["Open"]).sum())
    ma_order = bool(ma4.iloc[-1] > ma8.iloc[-1] > ma12.iloc[-1])
    ma4_up = bool(ma4.iloc[-1] > ma4.iloc[-2])
    ma8_up = bool(ma8.iloc[-1] > ma8.iloc[-2])
    ma12_up = bool(ma12.iloc[-1] > ma12.iloc[-2])
    macd_up = bool(macd.iloc[-1] > signal.iloc[-1] and macd.iloc[-1] > 0)
    recent_closes = recent["Close"]
    close_range_pct = float(recent_closes.max() / recent_closes.min() - 1)
    eight_quarter_high = float(confirmed["High"].tail(8).max())
    near_long_term_high = bool(float(close.iloc[-1]) >= eight_quarter_high * 0.88)
    recent_floor_holds = bool(
        float(recent["Low"].tail(2).min())
        >= float(recent["Low"].head(2).min()) * 0.92
    )
    score = close_rises * 4 + high_rises * 3 + low_rises * 3
    score += 20 if ma_order else 0
    score += 8 if ma4_up else 0
    score += 8 if ma8_up else 0
    score += 4 if ma12_up else 0
    score += bullish / 4 * 10
    score += 15 if macd_up else 7 if macd.iloc[-1] > 0 else 0
    if "Volume" in confirmed and len(confirmed) >= 8:
        current_volume = confirmed["Volume"].tail(4).mean()
        previous_volume = confirmed["Volume"].iloc[-8:-4].mean()
        if pd.notna(current_volume) and pd.notna(previous_volume) and current_volume >= previous_volume:
            score += 5

    def has_large_upper_wick(candle):
        body = abs(float(candle["Close"] - candle["Open"]))
        upper_wick = float(candle["High"] - max(candle["Open"], candle["Close"]))
        full_range = float(candle["High"] - candle["Low"])
        return bool(
            full_range > 0 and upper_wick / full_range >= 0.35
            and upper_wick > max(body * 1.2, float(candle["Close"]) * 0.025)
        )

    quarterly_large_upper_wick = has_large_upper_wick(confirmed.iloc[-1])
    if forming is not None:
        quarterly_large_upper_wick = quarterly_large_upper_wick or has_large_upper_wick(forming)
    monthly_confirmed = monthly
    monthly_forming = None
    if not monthly.empty and monthly.index[-1].to_period("M") == reference.to_period("M"):
        monthly_forming = monthly.iloc[-1]
        monthly_confirmed = monthly.iloc[:-1]
    monthly_large_upper_wick = bool(
        not monthly_confirmed.empty and has_large_upper_wick(monthly_confirmed.iloc[-1])
    )
    if monthly_forming is not None:
        monthly_large_upper_wick = monthly_large_upper_wick or has_large_upper_wick(monthly_forming)
    multi_timeframe_wick_risk = quarterly_large_upper_wick or monthly_large_upper_wick
    if multi_timeframe_wick_risk:
        score -= 15
    score = float(np.clip(score, 0, 100))
    clean_rising_trend = bool(
        score >= 70 and ma_order and ma8_up and ma12_up
        and high_rises >= 2 and low_rises >= 2
        and not multi_timeframe_wick_risk
    )
    high_level_consolidation = bool(
        ma8.iloc[-1] > ma12.iloc[-1]
        and ma8_up and ma12_up
        and macd.iloc[-1] > 0
        and float(close.iloc[-1]) >= float(ma12.iloc[-1])
        and close_range_pct <= 0.15
        and near_long_term_high
        and recent_floor_holds
        and not multi_timeframe_wick_risk
    )
    qualified = clean_rising_trend or high_level_consolidation
    pattern = "高値圏持ち合い" if high_level_consolidation and not clean_rising_trend else "上昇トレンド"
    if high_level_consolidation and not clean_rising_trend:
        reason = "長期上昇後の高値圏持ち合い（安値を崩さず上放れ待ち）"
    elif qualified and quarter_rsi >= 70:
        reason = "四半期RSIは高いが、ローソク足・移動平均・MACDがそろって上昇"
    elif qualified:
        reason = "四半期足の高値・安値と移動平均がきれいに上昇"
    elif quarterly_large_upper_wick and monthly_large_upper_wick:
        reason = "四半期足と月足に大きな上ヒゲがあり高値警戒・押し目待ち"
    elif quarterly_large_upper_wick:
        reason = "四半期足に大きな上ヒゲがあり高値警戒・押し目待ち"
    elif monthly_large_upper_wick:
        reason = "月足に大きな上ヒゲがあり高値警戒・押し目待ち"
    elif not ma_order:
        reason = "四半期移動平均が上昇順ではない"
    elif high_rises < 2 or low_rises < 2:
        reason = "四半期足の高値・安値切り上げが不足"
    else:
        reason = "四半期足強度70点未満"
    return {
        "quarterly_score": score, "quarterly_qualified": qualified,
        "quarterly_rsi": quarter_rsi, "quarterly_reason": reason,
        "quarterly_pattern": pattern if qualified else "対象外",
        "quarterly_high_level_consolidation": high_level_consolidation,
        "quarterly_close_range_pct": close_range_pct * 100,
        "quarterly_ma4": float(ma4.iloc[-1]), "quarterly_ma8": float(ma8.iloc[-1]),
        "quarterly_ma12": float(ma12.iloc[-1]), "quarterly_macd_up": macd_up,
        "quarterly_large_upper_wick": quarterly_large_upper_wick,
        "monthly_large_upper_wick": monthly_large_upper_wick,
        "multi_timeframe_wick_risk": multi_timeframe_wick_risk,
        "quarterly_last_confirmed": confirmed.index[-1].date().isoformat(),
        "quarterly_forming_close": float(forming["Close"]) if forming is not None else None,
    }


def calculate(code, name, hist):
    if hist is None or hist.empty:
        return None
    if isinstance(hist.columns, pd.MultiIndex):
        hist = hist.copy()
        hist.columns = hist.columns.get_level_values(0)
    required = {"Close", "High", "Low"}
    if not required.issubset(hist.columns):
        return None
    frame = hist.copy().dropna(subset=list(required))
    close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(close) < 80:
        return None
    high = pd.to_numeric(frame.loc[close.index, "High"], errors="coerce")
    low = pd.to_numeric(frame.loc[close.index, "Low"], errors="coerce")
    ma5, ma25 = close.rolling(5).mean(), close.rolling(25).mean()
    ma75, ma200 = close.rolling(75).mean(), close.rolling(200).mean()
    std = close.rolling(25).std()
    upper, lower = ma25 + 2 * std, ma25 - 2 * std
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    prev = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    volume = pd.to_numeric(frame.get("Volume"), errors="coerce") if "Volume" in frame else None
    vol, vr = None, None
    if volume is not None and not volume.dropna().empty:
        vol = float(volume.dropna().iloc[-1])
        base = volume.iloc[-21:-1].mean() if len(volume) >= 21 else np.nan
        vr = float(vol/base) if pd.notna(base) and base > 0 else None
    rsi_series = rsi14(close)
    px, rv = float(close.iloc[-1]), float(rsi_series.iloc[-1])
    rebound_confirmed = bool(
        px > float(close.iloc[-2])
        and rv > float(rsi_series.iloc[-2])
    )
    if "Open" in frame:
        opening = pd.to_numeric(frame.loc[close.index, "Open"], errors="coerce")
        if opening.tail(2).notna().all():
            body = abs(px - float(opening.iloc[-1]))
            wick = min(px, float(opening.iloc[-1])) - float(low.iloc[-1])
            rebound_confirmed = bool(rebound_confirmed or (
                close.iloc[-2] < opening.iloc[-2] and px > opening.iloc[-1]
                and px >= opening.iloc[-2] and opening.iloc[-1] <= close.iloc[-2]
            ) or (px >= opening.iloc[-1] and wick >= max(body, px * 0.005)))
    ma5_cross_up = bool(
        float(close.iloc[-2]) <= float(ma5.iloc[-2])
        and px > float(ma5.iloc[-1])
    )
    m25, m75 = float(ma25.iloc[-1]), float(ma75.iloc[-1])
    blo = float(lower.iloc[-1])
    bb_pos = float((px-m25) / max(float(std.iloc[-1]), 1e-9))
    recent_bb = pd.concat(
        [low.rename("low"), lower.rename("lower")], axis=1
    ).dropna().tail(3)
    bb_lower_touched = bool(
        not recent_bb.empty and (recent_bb["low"] <= recent_bb["lower"]).any()
    )
    trend = daily_trend_context(frame)
    pullback_zone = baseline_pullback_zone(
        rv, px, m25, bb_pos, False, m75, bb_lower_touched=bb_lower_touched,
    )
    review = buy_review_context(frame)
    bb_buy_signal = bool(
        trend and trend["buy_eligible"] and pullback_zone and rebound_confirmed
        and not buy_liquidity_issue(review["average_turnover_20d"])
    )
    score = float(np.clip((55-rv)/30*35, 0, 35))
    score += 25.0 if px <= blo*1.02 else float(np.clip((m25-px)/max(m25-blo,1e-9)*20,0,20))
    score += 12.0 if m25 >= m75 else 4.0
    score += 8.0 if float(macd.iloc[-1]) >= float(signal.iloc[-1]) else 2.0
    score += float(np.clip(((vr or 1)-0.8)*6, 0, 8))
    return {
        **(trend or {"buy_eligible": False}),
        **review,
        "code": str(code), "name": name or str(code), "price": px,
        "rsi": rv, "bb_position": bb_pos,
        "bb_lower_touched": bb_lower_touched,
        "rebound_confirmed": rebound_confirmed,
        "pullback_zone": pullback_zone,
        "bb_buy_signal": bb_buy_signal,
        "candidate_stage": "買い確認" if rebound_confirmed or ma5_cross_up else "先行買い候補",
        "ma5": float(ma5.iloc[-1]),
        "ma5_cross_up": ma5_cross_up,
        "ma5_distance_pct": (px / float(ma5.iloc[-1]) - 1) * 100,
        "ma5_bar_time": str(close.index[-1]),
        "ma25": m25, "ma75": m75,
        "ma200": float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else None,
        "macd": float(macd.iloc[-1]), "macd_signal": float(signal.iloc[-1]),
        "volume": vol, "volume_ratio": vr,
        "atr": float(atr.iloc[-1]), "score": float(np.clip(score, 0, 100)),
    }


def download_and_calculate(code, name=None, intraday=False):
    period, interval = ("60d", "15m") if intraday else ("5y", "1d")
    hist = yf.download(f"{code}.T", period=period, interval=interval,
                       auto_adjust=False, progress=False, threads=False)
    result = calculate(code, name, hist)
    if result is None:
        return None
    daily = hist if not intraday else yf.download(
        f"{code}.T", period="5y", interval="1d", auto_adjust=False,
        progress=False, threads=False)
    trend = daily_trend_context(daily)
    quarterly = quarterly_strength_context(daily)
    if trend:
        result.update(trend)
        # RSI is only a watch trigger. A failed daily trend gate can never
        # become a buy-ready state from a high intraday countertrend score.
        if not trend["buy_eligible"]:
            result["score"] = min(result["score"], 44.0)
        elif trend["tenkan_cross_up"] or trend["tenkan_above_kijun"]:
            result["score"] = min(100.0, result["score"] + 8.0)
    if quarterly:
        result.update(quarterly)
        result["daily_bb_overextended"] = bool((result.get("bb_position") or 0) >= 2.3)
    else:
        result["quarterly_reason"] = "四半期足の履歴不足"
        result["quarterly_qualified"] = False
    return result
