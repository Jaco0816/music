"""資料載入與標籤定義 (第 8 章)。

特徵:與 Qdrant 向量相同的 9 個 Spotify 音訊特徵 (全部是 float64)。
標籤:--target 決定
    japanese     日系 vs 非日系 (預設)。曲風標籤含 日本 / 日系 / 動漫 / vocaloid 者為 japanese。
    genre_group  japanese / chinese / korean / other 四分類 (此資料上很難學,僅供比較)。
    mode         major / minor (大調 / 小調)。
沒有曲風標籤的歌 (Spotify 沒提供) 不會被猜測,japanese / genre_group 會排除這些歌。
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parent / "歌單.csv"

FEATURES = [
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "liveness", "speechiness", "tempo", "loudness",
]
TARGETS = ("japanese", "genre_group", "mode")

JAPANESE_KEYS = ("日本", "日系", "動漫", "vocaloid")
CHINESE_KEYS = ("華語", "台灣", "馬來", "古風", "都市")


def _japanese(genres: str | None) -> str | None:
    if not isinstance(genres, str) or not genres.strip():
        return None
    return "japanese" if any(k in genres for k in JAPANESE_KEYS) else "non_japanese"


def _genre_group(genres: str | None) -> str | None:
    if not isinstance(genres, str) or not genres.strip():
        return None
    if "韓" in genres:
        return "korean"
    if any(k in genres for k in JAPANESE_KEYS):
        return "japanese"
    if any(k in genres for k in CHINESE_KEYS):
        return "chinese"
    return "other"


def make_target(df: pd.DataFrame, target: str) -> pd.Series:
    """回傳與 df 同索引的標籤 (無法標記者為 NaN)。"""
    if target == "japanese":
        return df["genres"].map(_japanese)
    if target == "genre_group":
        return df["genres"].map(_genre_group)
    if target == "mode":
        return df["mode"].map({1: "major", 0: "minor"})
    raise ValueError(f"未知的 target: {target};可用: {TARGETS}")


# ----------------------------------------------------------------------------
# 資料來源
# ----------------------------------------------------------------------------
def _song_id(spotify_id: str) -> str:
    """與第 7 章 load_to_postgres.msd_id('SO', ...) 相同的演算法,讓 CSV 與資料庫兩種來源的 song_id 一致。"""
    return "SO" + hashlib.sha1(spotify_id.encode("utf-8")).hexdigest()[:16].upper()


def _from_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig")
    df = pd.DataFrame({
        "song_id": raw["Track URI"].str.split(":").str[-1].map(_song_id),
        "title": raw["Track Name"],
        "artist": raw["Artist Name(s)"],
        "genres": raw["Genres"],
        "mode": raw["Mode"],
    })
    for f in FEATURES:
        df[f] = raw[f.capitalize()].astype("float64")
    return df.drop_duplicates("song_id").reset_index(drop=True)


def _from_postgres() -> pd.DataFrame:
    sys.path.insert(0, str(HERE.parent))  # 重用第 7 章的 db.py (讀 DATABASE_URL)
    import db

    sql = f"""
    SELECT s.song_id, s.title, a.artist_name AS artist, s.song_mode AS mode,
           {', '.join('s.' + f for f in FEATURES)},
           (SELECT string_agg(g.genre, ',' ORDER BY g.genre_id)
              FROM song_genres sg JOIN genres g ON g.genre_id = sg.genre_id
             WHERE sg.song_id = s.song_id) AS genres
    FROM songs s JOIN artists a ON a.artist_id = s.artist_id
    ORDER BY s.song_id
    """
    with db.connect() as con, con.cursor() as cur:
        cur.execute(sql)
        df = pd.DataFrame(cur.fetchall())
    df["song_id"] = df["song_id"].str.strip()
    for f in FEATURES:  # NUMERIC -> Decimal -> float64
        df[f] = df[f].astype("float64")
    return df


def load_dataset(source: str = "csv", csv_path: str | Path | None = None) -> pd.DataFrame:
    """source='csv' 讀歌單 CSV (不需要資料庫);'postgres' 讀第 7 章的資料庫 (需 DATABASE_URL)。"""
    if source == "csv":
        return _from_csv(Path(csv_path) if csv_path else DEFAULT_CSV)
    if source == "postgres":
        return _from_postgres()
    raise ValueError("source 必須是 csv 或 postgres")


def labeled_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """回傳 (X, y, 被排除的歌)。X 只含 FEATURES (float64);沒有標籤的歌會被排除。"""
    y_all = make_target(df, target)
    keep = y_all.notna()
    X = df.loc[keep, FEATURES].astype("float64").reset_index(drop=True)
    y = y_all[keep].reset_index(drop=True)
    return X, y, df.loc[~keep, ["song_id", "title", "artist"]]
