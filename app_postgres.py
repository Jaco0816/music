"""
音樂搜尋 / 推薦 API —— 以 PostgreSQL 為資料來源 (由 app_mysql.py 遷移)

本機執行:
    pip install -r requirements.txt
    export DATABASE_URL="postgresql://postgres:postgres@127.0.0.1:5432/music_db"
    uvicorn app_postgres:app --reload

Render 執行:  startCommand = uvicorn app_postgres:app --host 0.0.0.0 --port $PORT
    DATABASE_URL 由 render.yaml 自動注入。

資料流:
    啟動時 -> 建表 (IF NOT EXISTS);若 songs 是空的且找得到 歌單.csv,自動匯入 (AUTO_SEED=0 可關閉)
           -> 從 PostgreSQL 載入 songs/artists/genres 建立 BM25 索引與特徵矩陣 (記憶體)
           -> 重播既有行為: playlist_events(視為 like)、listening_history(非 playlist_add)、user_events
    POST /users/{id}/events -> 寫入 user_events (持久化) 並即時更新記憶體
    POST /admin/reload      -> 資料庫異動後呼叫,重建索引
"""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

import numpy as np
import psycopg
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

import db
import qdrant_store
from load_to_postgres import load_all
from main import EventType, Recommender, SearchEngine, Song  # 引擎與 main.py 共用

CSV_PATH = Path(os.getenv("SEED_CSV", str(db.HERE / "歌單.csv")))
AUTO_SEED = os.getenv("AUTO_SEED", "1") != "0"
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN")  # 有設定時,/admin/reload 需帶 X-Admin-Token

# 分類模型 (第 8、9 章) 需要的 9 個音訊特徵,順序與 chapter8/labels.py 的 FEATURES 相同
FEATURE_COLS = [
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "liveness", "speechiness", "tempo", "loudness",
]

SONG_SQL = """
SELECT s.song_id, s.title, s.release_title, s.year, s.popularity,
       s.danceability, s.energy, s.valence, s.acousticness, s.instrumentalness, s.tempo,
       a.artist_name AS main_artist,
       (SELECT string_agg(x.artist_name, ' / ' ORDER BY sa.position)
          FROM song_artists sa JOIN artists x ON x.artist_id = sa.artist_id
         WHERE sa.song_id = s.song_id) AS artists,
       (SELECT string_agg(g.genre, '|' ORDER BY g.genre_id)
          FROM song_genres sg JOIN genres g ON g.genre_id = sg.genre_id
         WHERE sg.song_id = s.song_id) AS genres,
       (SELECT MIN(m.spotify_id) FROM song_id_map m WHERE m.song_id = s.song_id) AS spotify_id
FROM songs s
JOIN artists a ON a.artist_id = s.artist_id
ORDER BY s.song_id
"""


def connect() -> psycopg.Connection:
    return db.connect()


def _f(v, lo: float, hi: float, default: float) -> float:
    """NULL / Decimal -> 夾在合法範圍內的 float,缺值給預設。"""
    return default if v is None else min(max(float(v), lo), hi)


def _ts(dt: datetime | None) -> float:
    if dt is None:
        return time.time()
    return (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).timestamp()


def _utc_str(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")


# ----------------------------------------------------------------------------
# 載入
# ----------------------------------------------------------------------------


def bootstrap(con) -> None:
    """建表;資料庫是空的就自動匯入 歌單.csv (讓 Render 第一次部署不用手動匯入)。"""
    db.apply_schema(con)
    with con.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM songs")
        n = cur.fetchone()["n"]
    if n == 0 and AUTO_SEED and CSV_PATH.exists():
        counts = load_all(con, CSV_PATH)
        print(f"[seed] 已匯入 {CSV_PATH.name}: {counts}")


def load_catalog(con) -> tuple[list[Song], list[str], list[str | None]]:
    with con.cursor() as cur:
        cur.execute(SONG_SQL)
        rows = cur.fetchall()
    songs: list[Song] = []
    ids: list[str] = []
    spotify_ids: list[str | None] = []  # 給前端內嵌 Spotify 播放器用
    for i, r in enumerate(rows, start=1):  # 引擎內部用 int id,對外一律用 CHAR(18) 的 song_id
        genres = [g for g in (r["genres"] or "").split("|") if g]
        songs.append(
            Song(
                id=i,
                title=r["title"],
                artist=r["artists"] or r["main_artist"],  # 所有合作藝人都可被搜尋
                album=r["release_title"] or "",
                genre=genres[0] if genres else "unknown",
                tags=genres,
                year=int(r["year"] or 0),
                popularity=_f(r["popularity"], 0, 100, 0),
                danceability=_f(r["danceability"], 0, 1, 0.5),
                energy=_f(r["energy"], 0, 1, 0.5),
                valence=_f(r["valence"], 0, 1, 0.5),
                acousticness=_f(r["acousticness"], 0, 1, 0.5),
                instrumentalness=_f(r["instrumentalness"], 0, 1, 0.0),
                tempo=_f(r["tempo"], 30, 250, 100),
            )
        )
        ids.append(r["song_id"])
        spotify_ids.append(r["spotify_id"])
    return songs, ids, spotify_ids


def replay_events(con, rec: Recommender, sid2id: dict[str, int], user_id: str | None = None) -> int:
    """重播資料庫中的行為;指定 user_id 時只重播該使用者 (清單異動後重建用)。"""
    n = 0
    flt = "" if user_id is None else " WHERE user_id = %s"
    args = None if user_id is None else (user_id,)
    with con.cursor() as cur:
        # 1) 加入歌單 = 明確正向訊號
        cur.execute("SELECT user_id, song_id, added_at FROM playlist_events" + flt, args)
        for r in cur.fetchall():
            if r["song_id"] in sid2id:
                rec.add_event(r["user_id"], sid2id[r["song_id"]], "like", _ts(r["added_at"]))
                n += 1
        # 2) Taste Profile 播放次數 -> 依次數分級 (沒有時間戳,視為「現在」)
        cur.execute(
            "SELECT user_id, song_id, play_count FROM listening_history WHERE source <> 'playlist_add'"
            + ("" if user_id is None else " AND user_id = %s"),
            args,
        )
        for r in cur.fetchall():
            if r["song_id"] in sid2id:
                c = r["play_count"]
                rec.add_event(r["user_id"], sid2id[r["song_id"]], "like" if c >= 5 else "complete" if c >= 2 else "play", None)
                n += 1
        # 3) 透過本 API 累積的行為 (含喜歡 / 不喜歡 / 跳過清單)
        cur.execute("SELECT user_id, song_id, event_type, created_at FROM user_events" + flt + " ORDER BY event_id", args)
        for r in cur.fetchall():
            if r["song_id"] in sid2id:
                rec.add_event(r["user_id"], sid2id[r["song_id"]], r["event_type"], _ts(r["created_at"]))
                n += 1
    return n


class State:
    def __init__(self) -> None:
        self.lock = RLock()
        self.songs: list[Song] = []
        self.ids: list[str] = []
        self.spotify_ids: list[str | None] = []
        self.sid2id: dict[str, int] = {}
        self.search: SearchEngine
        self.rec: Recommender
        self.qdrant = "disabled"

    def reload(self) -> dict:
        try:
            con = connect()
        except psycopg.OperationalError as e:
            raise RuntimeError(
                "資料庫連線失敗。請確認環境變數 DATABASE_URL 正確、資料庫已啟動;"
                "Web Service 與 Render Postgres 要在同一個 region 才能用 Internal URL。\n"
                f"原始訊息:{e}"
            ) from None
        try:
            bootstrap(con)
            songs, ids, spotify_ids = load_catalog(con)
            if not songs:
                raise RuntimeError("songs 資料表是空的,請執行 python load_to_postgres.py 或放入 歌單.csv")
            search, rec = SearchEngine(songs), Recommender(songs)
            sid2id = {sid: i + 1 for i, sid in enumerate(ids)}
            n_events = replay_events(con, rec, sid2id)
            self.qdrant = self._sync_qdrant(con)
        finally:
            con.close()
        with self.lock:
            self.songs, self.ids, self.sid2id, self.search, self.rec = songs, ids, sid2id, search, rec
            self.spotify_ids = spotify_ids
        return {"songs": len(songs), "events": n_events, "qdrant": self.qdrant}

    @staticmethod
    def _sync_qdrant(con) -> str:
        """把向量同步到 Qdrant;失敗只警告 (免費叢集可能休眠),相似歌曲會退回記憶體版。"""
        if not qdrant_store.enabled():
            return "disabled"
        try:
            n = qdrant_store.sync(con)
            print(f"[qdrant] 已同步 {n} 首歌")
            return f"synced:{n}"
        except Exception as e:  # noqa: BLE001
            print(f"[qdrant] 同步失敗,相似歌曲將使用記憶體版:{e}")
            return "error"


state = State()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.reload()
    yield


app = FastAPI(title="Music Search & Recommendation API (PostgreSQL)", version="1.0.0", lifespan=lifespan)


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------


def out(i: int, **extra) -> dict:
    s = state.songs[i]
    return {
        "song_id": state.ids[i],
        "spotify_id": state.spotify_ids[i],
        "title": s.title,
        "artist": s.artist,
        "album": s.album,
        "genres": s.tags,
        "year": s.year or None,
        "popularity": s.popularity,
        "valence": s.valence,
        "energy": s.energy,
        "danceability": s.danceability,
        "tempo": s.tempo,
        **extra,
    }


def idx_of(song_id: str) -> int:
    i = state.sid2id.get(song_id)
    if i is None:
        raise HTTPException(404, f"song {song_id} not found")
    return i - 1


class EventIn(BaseModel):
    song_id: str
    type: EventType


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------


@app.get("/health")
def health():
    return {"songs": len(state.songs), "users_with_events": len(state.rec.events), "qdrant": state.qdrant}


@app.get("/health/qdrant")
def health_qdrant():
    """實際連線檢查 Qdrant (不放在 /health,避免 Render 健康檢查被 Qdrant 拖慢)。"""
    if not qdrant_store.enabled():
        return {"enabled": False}
    try:
        return {"enabled": True, **qdrant_store.info()}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"Qdrant 無法連線:{e}")


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, description="歌名 / 歌手 / 專輯 / 曲風,支援中文與拼字容錯"),
    limit: int = Query(10, ge=1, le=50),
    genre: str | None = Query(None, description="曲風過濾 (子字串比對,如 pop 會包含 mandopop)"),
):
    with state.lock:
        hits = state.search.search(q, limit * 5 if genre else limit)
        if genre:
            g = genre.lower()
            hits = [(s, sc) for s, sc in hits if any(g in t.lower() for t in s.tags)][:limit]
        res = [out(s.id - 1, score=round(sc, 4)) for s, sc in hits]
    return {"query": q, "count": len(res), "results": res}


@app.get("/songs/{song_id}")
def get_song(song_id: str):
    return out(idx_of(song_id))


@app.get("/songs/{song_id}/features")
def song_features(song_id: str):
    """回傳分類模型需要的 9 個音訊特徵 (前端把它們送給第 9 章的 BentoML 服務)。
    /songs/{id} 只含部分特徵 (沒有 liveness / speechiness / loudness),所以另外查資料庫。"""
    i = idx_of(song_id)
    con = connect()
    try:
        with con.cursor() as cur:
            cur.execute(f"SELECT {', '.join(FEATURE_COLS)} FROM songs WHERE song_id = %s", (song_id,))
            row = cur.fetchone()
    finally:
        con.close()
    if row is None:
        raise HTTPException(404, f"song {song_id} not found")
    return {
        "song_id": song_id,
        "title": state.songs[i].title,
        **{k: (None if row[k] is None else float(row[k])) for k in FEATURE_COLS},
    }


@app.get("/songs/{song_id}/similar")
def similar(
    song_id: str,
    limit: int = Query(10, ge=1, le=50),
    genre: str | None = Query(None, description="只在某曲風內找,須與資料庫曲風名稱完全相同 (如「日本流行音樂」);僅 Qdrant 引擎支援"),
    engine: str | None = Query(None, pattern="^(qdrant|memory)$", description="指定引擎;預設有設定 Qdrant 就用 Qdrant"),
):
    """相似歌曲。
    - qdrant:純音訊特徵 (舞動性、能量、情緒、原聲度、節奏、響度...) 的餘弦相似度,由 Qdrant 查詢。
    - memory:原本的混合分數 (音訊 + 曲風標籤 + 協同過濾),在記憶體內計算。"""
    i = idx_of(song_id)
    if engine != "memory" and qdrant_store.enabled():
        try:
            hits = qdrant_store.similar(state.ids[i], limit, genre)
            with state.lock:
                res = [out(state.sid2id[sid] - 1, similarity=round(sc, 4)) for sid, sc in hits if sid in state.sid2id]
            return {"song_id": song_id, "engine": "qdrant", "results": res}
        except Exception as e:  # noqa: BLE001
            if engine == "qdrant":
                raise HTTPException(503, f"Qdrant 查詢失敗:{e}")
            print(f"[qdrant] 查詢失敗,改用記憶體版:{e}")
    with state.lock:
        res = state.rec.similar(i + 1, limit)
        return {"song_id": song_id, "engine": "memory", "results": [out(j, similarity=round(sim, 4)) for j, sim in res]}


@app.get("/users")
def list_users(limit: int = Query(20, ge=1, le=200)):
    """列出使用者 (user_id 為雜湊值,先從這裡找到可用的 id)。"""
    con = connect()
    try:
        with con.cursor() as cur:
            cur.execute(
                "SELECT u.user_id, u.spotify_user_id, COUNT(p.song_id) AS playlist_adds "
                "FROM users u LEFT JOIN playlist_events p ON p.user_id = u.user_id "
                "GROUP BY u.user_id, u.spotify_user_id ORDER BY playlist_adds DESC LIMIT %s",
                (limit,),
            )
            return {"results": cur.fetchall()}
    finally:
        con.close()


LIST_KINDS = ("like", "dislike", "skip")


def _rebuild_user(con, user_id: str) -> None:
    """清單異動 (有刪除舊紀錄) 後,以資料庫為準重建該使用者的記憶體行為。"""
    with state.lock:
        state.rec.reset_user(user_id)
        replay_events(con, state.rec, state.sid2id, user_id)


@app.post("/users/{user_id}/events", status_code=201)
def add_event(user_id: str, ev: EventIn):
    """記錄行為:play / complete / like / skip / dislike。
    - like / dislike 互斥:標記其中一個會自動取消另一個與跳過紀錄 (改變心意)。
    - 同一首歌的 like / dislike / skip 各只保留一筆,重複按不會累加。"""
    i = idx_of(ev.song_id)
    now = datetime.now(timezone.utc)
    con = connect()
    try:
        with con.cursor() as cur:
            if ev.type in ("like", "dislike"):
                cur.execute(
                    "DELETE FROM user_events WHERE user_id=%s AND song_id=%s AND event_type IN ('like','dislike','skip')",
                    (user_id, ev.song_id),
                )
            elif ev.type == "skip":
                cur.execute("DELETE FROM user_events WHERE user_id=%s AND song_id=%s AND event_type='skip'", (user_id, ev.song_id))
            cur.execute(
                "INSERT INTO user_events (user_id, song_id, event_type, created_at) VALUES (%s,%s,%s,%s)",
                (user_id, ev.song_id, ev.type, now),
            )
        con.commit()
        if ev.type in LIST_KINDS:
            _rebuild_user(con, user_id)
        else:
            with state.lock:
                state.rec.add_event(user_id, i + 1, ev.type, now.timestamp())
    finally:
        con.close()
    return {"ok": True}


@app.get("/users/{user_id}/lists")
def get_lists(user_id: str):
    """使用者的喜歡 / 不喜歡 / 跳過清單 (最新的在前)。已標記喜歡或不喜歡的歌不會再出現在跳過清單。"""
    con = connect()
    try:
        with con.cursor() as cur:
            cur.execute(
                "SELECT song_id, event_type, MAX(created_at) AS last_at FROM user_events "
                "WHERE user_id=%s AND event_type IN ('like','dislike','skip') "
                "GROUP BY song_id, event_type ORDER BY last_at DESC",
                (user_id,),
            )
            rows = cur.fetchall()
    finally:
        con.close()
    decided = {r["song_id"] for r in rows if r["event_type"] in ("like", "dislike")}
    result: dict[str, list] = {k: [] for k in LIST_KINDS}
    with state.lock:
        for r in rows:
            kind, sid = r["event_type"], r["song_id"]
            if kind == "skip" and sid in decided:
                continue
            i = state.sid2id.get(sid)
            if i is not None:
                result[kind].append(out(i - 1, added_at=_utc_str(r["last_at"])))
    return {"user_id": user_id, **result, "counts": {k: len(v) for k, v in result.items()}}


@app.delete("/users/{user_id}/lists/{kind}/{song_id}")
def remove_from_list(user_id: str, kind: str, song_id: str):
    """把歌從清單移出 (刪除對應的行為紀錄,推薦也會同步還原)。"""
    if kind not in LIST_KINDS:
        raise HTTPException(404, f"unknown list: {kind}")
    idx_of(song_id)
    con = connect()
    try:
        with con.cursor() as cur:
            cur.execute("DELETE FROM user_events WHERE user_id=%s AND song_id=%s AND event_type=%s", (user_id, song_id, kind))
        con.commit()
        _rebuild_user(con, user_id)
    finally:
        con.close()
    return {"ok": True}


@app.get("/users/{user_id}/recommendations")
def recommendations(
    user_id: str,
    limit: int = Query(10, ge=1, le=50),
    diversity: float = Query(0.3, ge=0, le=1, description="0=純相關性, 1=最大多樣性"),
    seed_genres: list[str] | None = Query(None, description="冷啟動時的偏好曲風,如 mandopop"),
    include_seen: bool = Query(False, description="true = 也推薦使用者已加入 / 聽過的歌 (只排除跳過與不喜歡的)"),
    q: str | None = Query(None, description="關鍵字 (歌名 / 歌手 / 曲風的一部分):找出符合的歌,推薦風格相近的歌"),
):
    seeds: list[str] = []
    with state.lock:
        if q and q.strip():
            hits = state.search.search(q.strip(), 5)
            seed_idx = [s.id - 1 for s, _ in hits]
            seeds = [state.songs[i].title for i in seed_idx]
            recs = state.rec.recommend_from_seeds(user_id, seed_idx, limit, diversity, include_seen)
        else:
            recs = state.rec.recommend(user_id, limit, diversity, seed_genres, include_seen)
        res = [out(r["idx"], score=round(r["score"], 4), reason=r["reason"], score_parts=r["parts"]) for r in recs]
        seen_count = len({i for i, _, _ in state.rec.events.get(user_id, [])})
        total = len(state.songs)
    return {"user_id": user_id, "query": q, "seeds": seeds, "results": res, "seen_count": seen_count, "total_songs": total}


@app.get("/popular")
def popular(limit: int = Query(10, ge=1, le=50)):
    with state.lock:
        pop = state.rec._popularity()
        return {"results": [out(int(i), score=round(float(pop[i]), 4)) for i in np.argsort(-pop)[:limit]]}


@app.post("/admin/reload")
def reload_catalog(x_admin_token: str | None = Header(None)):
    """資料庫異動 (例如重新跑 load_to_postgres.py) 後呼叫,重建索引與特徵矩陣。"""
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "invalid admin token")
    return state.reload()


if __name__ == "__main__":  # 直接 python 執行時啟動伺服器
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    print(f"API 啟動中,請開啟 http://127.0.0.1:{port}/docs (按 Ctrl+C 結束)")
    uvicorn.run(app, host="0.0.0.0", port=port)
