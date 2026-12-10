import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA_DIR = os.getenv("STOCKNOTE_DATA_DIR", "data")
# Keep browser uploads separate from the versioned input to the scheduled scan.
UNIVERSE_STORAGE_VERSION = 2
UNIVERSE_PATH = os.path.join(DATA_DIR, "registered_universe.csv")
META_PATH = os.path.join(DATA_DIR, "registered_universe_meta.json")
JPX_UNIVERSE_COUNT = 3689
JPX_UNIVERSE_PATH = Path(__file__).resolve().parent / "data" / "東証全33業種_一括.csv"
JPX_COLUMNS = ["コード", "銘柄名"]


def load_jpx_universe():
    frame = pd.read_csv(JPX_UNIVERSE_PATH, dtype=str, encoding="utf-8-sig", usecols=JPX_COLUMNS)
    if len(frame) != JPX_UNIVERSE_COUNT or frame["コード"].isna().any() or not frame["コード"].is_unique:
        raise ValueError("全33業種リストの銘柄数または証券コードが正しくありません。")
    return frame.assign(入力CSV=JPX_UNIVERSE_PATH.name)


def matches_jpx_universe(frame):
    if len(frame) != JPX_UNIVERSE_COUNT:
        return False
    try:
        expected = load_jpx_universe()
    except (OSError, ValueError):
        return False
    pairs = set(frame[JPX_COLUMNS].itertuples(index=False, name=None))
    return pairs == set(expected[JPX_COLUMNS].itertuples(index=False, name=None))


def _ensure_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def save_universe(frame: pd.DataFrame, source_files=None):
    _ensure_dir()
    frame.to_csv(UNIVERSE_PATH, index=False, encoding="utf-8-sig")
    meta = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "source_files": list(source_files or []),
        "count": int(len(frame)),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def load_universe():
    if not os.path.exists(UNIVERSE_PATH):
        return None, None
    frame = pd.read_csv(UNIVERSE_PATH, dtype=str, encoding="utf-8-sig")
    meta = None
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = None
    return frame, meta


def delete_universe():
    removed = False
    for path in (UNIVERSE_PATH, META_PATH):
        if os.path.exists(path):
            os.remove(path)
            removed = True
    return removed
