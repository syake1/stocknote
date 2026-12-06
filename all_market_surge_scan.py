"""Scan all domestic TSE operating companies for verified surge setups."""

from __future__ import annotations

import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

from stocknote_market_status import refresh_market_restrictions, stock_code
from stocknote_surge import (
    historical_market_order_events,
    load_jpx_universe,
    rank_surge_candidates,
    save_surge_backtest,
    save_surge_candidates,
    summarize_market_order_backtest,
    surge_snapshot,
    verified_morning_threshold,
)


WEBHOOK = os.getenv("DISCORD_WEBHOOK", "").strip()
SEND_DISCORD = os.getenv("SURGE_SEND_DISCORD", "1") == "1"
BATCH_SIZE = int(os.getenv("SURGE_BATCH_SIZE", "80"))
RESULT_LIMIT = int(os.getenv("SURGE_RESULT_LIMIT", "100"))
UNIVERSE_LIMIT = int(os.getenv("SURGE_UNIVERSE_LIMIT", "0"))


def batch_frame(data, ticker):
    if data is None or data.empty:
        return pd.DataFrame()
    if not isinstance(data.columns, pd.MultiIndex):
        return data.copy()
    for level in range(data.columns.nlevels):
        if ticker not in data.columns.get_level_values(level):
            continue
        try:
            frame = data.xs(ticker, axis=1, level=level, drop_level=True).copy()
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(-1)
            return frame.dropna(how="all")
        except Exception:
            continue
    return pd.DataFrame()


def download_batch(items):
    tickers = [f"{row.コード}.T" for row in items.itertuples(index=False)]
    return yf.download(
        tickers,
        period="10mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
        timeout=30,
    )


def build_discord_message(candidates, summary, threshold, scanned, failed, *,
                          early_events=(), signal_date=None):
    now = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y/%m/%d %H:%M")
    lines = [f"🚀 **Stocknote 東証全市場・急騰初動**  {now}"]
    lines.append(f"東証全市場 {scanned}銘柄を検証 / 株価取得失敗 {failed}銘柄")
    if signal_date:
        lines.append(f"判定に使った日足: {signal_date}")
    if threshold is None:
        lines.append("**買い：0銘柄（急騰初動ルール）**")
        lines.append("検証基準未達のため、成行買いサインは出さず、監視のみを表示します。")
    watches = candidates[candidates["判定"].eq("監視")] if not candidates.empty else candidates
    is_early = watches.get("先回り監視", pd.Series(False, index=watches.index)).eq(True)
    lines.append("**先回り監視（高値更新前・買いサインではありません）**")
    early = watches.loc[is_early].head(5)
    if early.empty:
        lines.append("今回は新たに監視条件を満たした銘柄はありません。")
    for rank, row in enumerate(early.to_dict("records"), 1):
        lines.append(
            f"{rank}. **{row['コード']} {row['銘柄名']}** / {row['業種']}"
            f" / 前日比 {row['前日比%']:+.2f}% / 出来高 {row['出来高倍率']:.1f}倍"
            f" / 直近5日高値 ¥{row['直近5日高値']:,.1f}"
        )
    if early_events:
        n = len(early_events)
        day_hits = sum(day for day, _ in early_events)
        week_hits = sum(week for _, week in early_events)
        lines.append(
            f"過去 {n:,}件 / 翌営業日の始値比+5%に高値が到達:"
            f" 当日 {day_hits / n:.1%}・5営業日以内 {week_hits / n:.1%}"
            "（利益率ではありません）"
        )
    morning = candidates[candidates["判定"].eq("朝成候補")].head(10) if not candidates.empty else pd.DataFrame()
    if morning.empty:
        watch = watches.loc[~is_early].head(5)
        if not watch.empty:
            lines.append("📋 **監視銘柄（急騰前の初動監視・買いではありません）**")
            for rank, row in enumerate(watch.to_dict("records"), 1):
                lines.append(
                    f"{rank}. **{row['コード']} {row['銘柄名']}**  {row['急騰初動点']:.1f}点"
                    f" / {row['業種']} / 前日比 {row['前日比%']:+.2f}%"
                    f" / 5日線乖離 {row['5日線乖離%']:+.2f}%"
                    f" / 出来高 {row['出来高倍率']:.1f}倍"
                )
            lines.append("初動点は監視順位の点数です。上昇確率や買い推奨を示すものではありません。")
    else:
        lines.append(f"**買い：{len(morning)}銘柄（急騰初動ルール）**")
        lines.append("SBIの寄付き気配が前日終値比+3%以上なら成行見送りです。")
        for rank, row in enumerate(morning.to_dict("records"), 1):
            lines.append(
                f"{rank}. **{row['コード']} {row['銘柄名']}**  {row['急騰初動点']:.1f}点"
                f" / {row['業種']} / 前日比 {row['前日比%']:+.2f}%"
                f" / 出来高 {row['出来高倍率']:.1f}倍 / {row['理由']}"
            )
    if threshold is None:
        lines.append("朝成バックテスト：基準未達")
        if not summary.empty:
            best = summary.sort_values(
                ["5日平均損益%", "5日勝率%"], ascending=False
            ).iloc[0]
            lines.append(
                f"現在の最良: {int(best['基準点'])}点 / {int(best['件数'])}件"
                f" / 5日勝率 {best['5日勝率%']:.1f}%"
                f" / 平均 {best['5日平均損益%']:+.2f}%"
                "（合格目安: 勝率55%以上・平均+0.50%以上）"
            )
    else:
        selected = summary[summary["基準点"].eq(threshold)].iloc[0]
        lines.append(
            f"検証合格: {int(selected['件数'])}件 / 5日勝率 {selected['5日勝率%']:.1f}%"
            f" / 平均 {selected['5日平均損益%']:+.2f}%"
            f" / 5日以内+5% {selected['5日以内+5%到達率']:.1f}%"
        )
    return "\n".join(lines)[:1950]


def post_discord(message):
    print(message)
    if not WEBHOOK or not SEND_DISCORD:
        print("Discord notification skipped.")
        return
    response = requests.post(WEBHOOK, json={"content": message}, timeout=20)
    response.raise_for_status()


def main():
    universe = load_jpx_universe(refresh=True)
    if UNIVERSE_LIMIT > 0:
        universe = universe.head(UNIVERSE_LIMIT).copy()
    if universe.empty:
        raise SystemExit("JPXの東証全市場銘柄を取得できませんでした")
    restrictions = refresh_market_restrictions()

    snapshots = []
    backtest_events = []
    early_events = []
    scan_time = datetime.now(ZoneInfo("Asia/Tokyo"))
    failed = 0
    total = len(universe)
    for start in range(0, total, BATCH_SIZE):
        batch = universe.iloc[start:start + BATCH_SIZE].copy()
        try:
            downloaded = download_batch(batch)
        except Exception as exc:
            print(f"WARN batch {start + 1}-{start + len(batch)}: {exc}")
            downloaded = pd.DataFrame()
        for row in batch.to_dict("records"):
            code = row["コード"]
            history = batch_frame(downloaded, f"{code}.T")
            if history.empty:
                failed += 1
                continue
            snapshot = surge_snapshot(code, row["銘柄名"], row["市場"], row["業種"], history, now=scan_time)
            if snapshot and stock_code(code) not in restrictions:
                snapshots.append(snapshot)
            backtest_events.extend(
                historical_market_order_events(code, history, now=scan_time, early_events=early_events)
            )
        print(
            f"scanned {min(start + BATCH_SIZE, total)}/{total}"
            f" / snapshots {len(snapshots)} / backtest events {len(backtest_events)}"
        )
        time.sleep(0.4)

    summary = summarize_market_order_backtest(backtest_events)
    threshold = verified_morning_threshold(summary)
    candidates = rank_surge_candidates(
        snapshots,
        limit=RESULT_LIMIT,
        verified_threshold=threshold,
    )
    save_surge_backtest(summary)
    meta = save_surge_candidates(candidates, scanned=total, failed=failed)
    meta["verified_threshold"] = threshold
    meta["verification_passed"] = threshold is not None
    from stocknote_surge import SURGE_META_PATH
    import json
    with open(SURGE_META_PATH, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)

    message = build_discord_message(
        candidates, summary, threshold, total, failed,
        early_events=early_events,
        signal_date=max((row["判定日"] for row in snapshots), default=None),
    )
    post_discord(message)
    print(summary.to_string(index=False))
    print(
        f"all-market surge scan complete: {len(candidates)} candidates"
        f" / verified threshold: {threshold}"
    )


if __name__ == "__main__":
    main()
