#!/usr/bin/env python3
"""
把 Spotify 歌單 CSV (Exportify 格式) 載入 PostgreSQL。可重複執行
(使用 ON CONFLICT DO UPDATE,不會產生重複資料)。

安裝:   pip install pandas "psycopg[binary]"
用法:
    export DATABASE_URL="postgresql://user:pass@host:5432/dbname"
    python load_to_postgres.py                 # 載入同資料夾的 歌單.csv (表不存在會自動建立)
    python load_to_postgres.py --init          # 先刪除所有資料表再重建 (會清空!)
    python load_to_postgres.py --multi-user    # 依 Added By 區分多位使用者
    python load_to_postgres.py --triplets train_triplets.txt
    python load_to_postgres.py --database-url postgresql://...   # 不用環境變數時
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from psycopg.rows import tuple_row

import db

HERE = Path(__file__).resolve().parent
MY_USER_ID = "me"  # CSV 的 Added By 沒有內容時使用的名稱

COUNT_TABLES = ["artists", "song_artists", "songs", "genres",
                "song_genres", "users", "playlist_events", "listening_history"]

SONG_COLS = [
    "song_id", "track_id", "title", "release_title", "artist_id", "year", "release_date",
    "duration", "tempo", "loudness", "song_key", "song_mode", "time_signature",
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "liveness", "speechiness", "popularity", "explicit",
]


# --------------------------------------------------------------------------
# 工具函式
# --------------------------------------------------------------------------
def msd_id(prefix: str, seed: str, n: int = 16) -> str:
    """MSD 風格的固定 ID:同輸入永遠得到同輸出,重跑不會變。"""
    return prefix + hashlib.sha1(seed.encode("utf-8")).hexdigest()[:n].upper()


def nn(v):
    """pandas NaN / NaT -> None (SQL NULL);numpy 型別 -> Python 原生型別。"""
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v


def ni(v):
    """同 nn,但轉成 int (CSV 有缺值時整數欄會變 float)。"""
    v = nn(v)
    return None if v is None else int(v)


# --------------------------------------------------------------------------
# 1. 讀取與清理 CSV
# --------------------------------------------------------------------------
def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = ["Track URI", "Track Name", "Artist Name(s)", "Duration (ms)"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV 缺少必要欄位: {missing}")

    df = df.drop_duplicates("Track URI").copy()
    df["spotify_id"] = df["Track URI"].str.split(":").str[-1]
    df["release_dt"] = pd.to_datetime(df["Release Date"], errors="coerce")
    df["year"] = df["release_dt"].dt.year
    df["explicit_b"] = df["Explicit"].astype(str).str.lower().eq("true")
    df["added_at"] = pd.to_datetime(df["Added At"], utc=True, errors="coerce")

    # Spotify 以 ';' 分隔多位藝人;第一位視為主藝人
    df["artist_list"] = df["Artist Name(s)"].map(
        lambda v: [a.strip() for a in str(v).split(";") if a.strip()])
    df["artist_id"] = df["artist_list"].map(lambda l: msd_id("AR", l[0]))
    df["song_id"] = df["spotify_id"].map(lambda s: msd_id("SO", s))
    df["track_id"] = df["spotify_id"].map(lambda s: msd_id("TR", s))
    return df


# --------------------------------------------------------------------------
# 2. 寫入各資料表
# --------------------------------------------------------------------------
def load_artists(cur, df):
    rows = {(msd_id("AR", n), n) for names in df["artist_list"] for n in names}
    cur.executemany(
        "INSERT INTO artists (artist_id, artist_name) VALUES (%s,%s) "
        "ON CONFLICT (artist_id) DO UPDATE SET artist_name = EXCLUDED.artist_name",
        sorted(rows))


def load_songs(cur, df):
    songs, maps, links = [], [], []
    for r in df.to_dict("records"):
        rel = None if pd.isna(r["release_dt"]) else r["release_dt"].date()
        songs.append((
            r["song_id"], r["track_id"], r["Track Name"], nn(r["Album Name"]), r["artist_id"],
            ni(r["year"]), rel, r["Duration (ms)"] / 1000.0, nn(r["Tempo"]), nn(r["Loudness"]),
            ni(r["Key"]), ni(r["Mode"]), ni(r["Time Signature"]),
            nn(r["Danceability"]), nn(r["Energy"]), nn(r["Valence"]), nn(r["Acousticness"]),
            nn(r["Instrumentalness"]), nn(r["Liveness"]), nn(r["Speechiness"]),
            ni(r["Popularity"]), bool(r["explicit_b"])))
        maps.append((r["spotify_id"], r["song_id"]))
        for pos, n in enumerate(r["artist_list"]):
            links.append((r["song_id"], msd_id("AR", n), pos))

    cur.executemany(
        f"INSERT INTO songs ({', '.join(SONG_COLS)}) "
        f"VALUES ({', '.join(['%s'] * len(SONG_COLS))}) "
        "ON CONFLICT (song_id) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in SONG_COLS[1:]), songs)
    cur.executemany(
        "INSERT INTO song_id_map (spotify_id, song_id) VALUES (%s,%s) "
        "ON CONFLICT (spotify_id) DO UPDATE SET song_id = EXCLUDED.song_id", maps)
    cur.executemany(
        "INSERT INTO song_artists (song_id, artist_id, position) VALUES (%s,%s,%s) "
        "ON CONFLICT (song_id, artist_id) DO UPDATE SET position = EXCLUDED.position", links)


def load_genres(cur, df):
    """Genres 為逗號分隔字串 -> 多對多。空值代表 Spotify 沒提供,不填補。"""
    pairs = set()
    for r in df[["song_id", "Genres"]].itertuples(index=False):
        if isinstance(r.Genres, str):
            for g in {x.strip() for x in r.Genres.split(",") if x.strip()}:
                pairs.add((r.song_id, g))
    cur.executemany("INSERT INTO genres (genre) VALUES (%s) ON CONFLICT (genre) DO NOTHING",
                    [(g,) for g in sorted({g for _, g in pairs})])
    cur.execute("SELECT genre, genre_id FROM genres")
    gid = dict(cur.fetchall())
    cur.executemany("INSERT INTO song_genres (song_id, genre_id) VALUES (%s,%s) "
                    "ON CONFLICT DO NOTHING",
                    [(s, gid[g]) for s, g in sorted(pairs)])


def load_listening(cur, df, single_user: bool):
    """使用者 + 歌單加入事件 + 聆聽紀錄 (Taste Profile 格式)。"""
    d = df.dropna(subset=["added_at"]).copy()
    if single_user:  # 全部歸給出現最多次的 Added By (沒有則用 MY_USER_ID)
        top = d["Added By"].dropna().mode()
        d["Added By"] = top.iloc[0] if len(top) else MY_USER_ID
    else:
        d = d.dropna(subset=["Added By"])
    users = {u: hashlib.sha1(u.encode()).hexdigest() for u in d["Added By"].unique()}
    cur.executemany("INSERT INTO users (user_id, spotify_user_id) VALUES (%s,%s) "
                    "ON CONFLICT (user_id) DO UPDATE SET spotify_user_id = EXCLUDED.spotify_user_id",
                    [(h, u) for u, h in users.items()])
    events = [(users[r["Added By"]], r["song_id"], r["added_at"].to_pydatetime())
              for r in d.to_dict("records")]
    cur.executemany("INSERT INTO playlist_events (user_id, song_id, added_at) VALUES (%s,%s,%s) "
                    "ON CONFLICT (user_id, song_id) DO UPDATE SET added_at = EXCLUDED.added_at",
                    events)
    # CSV 沒有播放次數 -> 只能當隱式回饋:加入歌單 = 1
    cur.executemany("INSERT INTO listening_history (user_id, song_id, source, play_count) "
                    "VALUES (%s,%s,'playlist_add',1) "
                    "ON CONFLICT (user_id, song_id, source) DO UPDATE SET play_count = 1",
                    [(u, s) for u, s, _ in events])


def load_triplets(cur, path, batch=5000):
    """匯入真 Taste Profile (只保留 song_id_map.msd_song_id 已配對的歌)。"""
    cur.execute("SELECT msd_song_id, song_id FROM song_id_map WHERE msd_song_id IS NOT NULL")
    known = dict(cur.fetchall())
    if not known:
        print("song_id_map 尚無 msd_song_id,略過 Taste Profile 匯入")
        return
    buf, users, kept, skipped = [], set(), 0, 0

    def flush():
        cur.executemany("INSERT INTO users (user_id) VALUES (%s) ON CONFLICT DO NOTHING",
                        [(u,) for u in users])
        cur.executemany(
            "INSERT INTO listening_history (user_id, song_id, source, play_count) "
            "VALUES (%s,%s,'taste_profile',%s) "
            "ON CONFLICT (user_id, song_id, source) DO UPDATE SET play_count = EXCLUDED.play_count",
            buf)
        buf.clear(); users.clear()

    with open(path, encoding="utf-8") as f:
        for line in f:
            u, msd_song, cnt = line.rstrip("\n").split("\t")
            if msd_song not in known:
                skipped += 1
                continue
            users.add(u); buf.append((u, known[msd_song], int(cnt))); kept += 1
            if len(buf) >= batch:
                flush()
    if buf:
        flush()
    print(f"Taste Profile: 匯入 {kept} 筆,略過 {skipped} 筆 (歌曲不在庫內)")


# --------------------------------------------------------------------------
# 對外入口 (CLI 與 app_postgres.py 的自動匯入都用這個)
# --------------------------------------------------------------------------
def load_all(con, csv_path, single_user: bool = True, triplets: str | None = None) -> dict[str, int]:
    """把 CSV 寫進資料庫並 commit,回傳各表筆數。"""
    df = load_csv(csv_path)
    counts: dict[str, int] = {}
    try:
        with con.cursor(row_factory=tuple_row) as cur:
            load_artists(cur, df)
            load_songs(cur, df)
            load_genres(cur, df)
            load_listening(cur, df, single_user)
            if triplets:
                load_triplets(cur, triplets)
            con.commit()
            for t in COUNT_TABLES:
                cur.execute(f"SELECT COUNT(*) FROM {t}")
                counts[t] = cur.fetchone()[0]
    except Exception:
        con.rollback()
        raise
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("csv", nargs="?", default=str(HERE / "歌單.csv"),
                    help="預設:與本程式同資料夾的 歌單.csv")
    ap.add_argument("--database-url", help="覆蓋環境變數 DATABASE_URL")
    ap.add_argument("--init", action="store_true", help="先刪除所有資料表再重建 (會清空!)")
    ap.add_argument("--triplets", help="Taste Profile 檔 (user<TAB>song<TAB>count)")
    ap.add_argument("--multi-user", action="store_true",
                    help="依 Added By 區分多位使用者 (預設:全部歸給同一位)")
    a = ap.parse_args()
    if a.database_url:
        db.DATABASE_URL = a.database_url
    if not Path(a.csv).exists():
        sys.exit(f"找不到 CSV: {a.csv}")

    try:
        con = db.connect()
    except Exception as e:
        sys.exit(f"無法連線資料庫:{e}\n請確認 DATABASE_URL 正確、服務已啟動 "
                 "(Render 在本機連線要用 External Database URL)")
    with con:
        print("建立資料表 ..." if not a.init else "重建資料表 (已清空舊資料) ...")
        db.apply_schema(con, reset=a.init)
        counts = load_all(con, a.csv, single_user=not a.multi_user, triplets=a.triplets)
    print("載入完成:")
    for t, n in counts.items():
        print(f"  {t:18s}{n:>6d}")


if __name__ == "__main__":
    main()
