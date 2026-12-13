"""
Qdrant 向量資料庫:把每首歌的音訊特徵存成向量,用來找「聽起來像」的歌。

環境變數:
    QDRANT_URL       Qdrant Cloud 叢集網址,如 https://xxxx.us-east4-0.gcp.cloud.qdrant.io:6333
                     (不設定 = 停用 Qdrant,API 會退回記憶體版相似度)
                     本機測試可用 ":memory:" (行程內暫存) 或 http://127.0.0.1:6333 (docker)
    QDRANT_API_KEY   Cloud 叢集的 Database API key
    QDRANT_COLLECTION  集合名稱,預設 songs

手動同步:
    python qdrant_store.py            # PostgreSQL -> Qdrant (upsert,並刪掉已不存在的歌)
    python qdrant_store.py --recreate # 刪掉集合重建
    python qdrant_store.py --query SO1234...  # 測試相似歌曲查詢
"""
from __future__ import annotations

import argparse
import os
import uuid
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, models

import db

COLLECTION = os.getenv("QDRANT_COLLECTION", "songs")

# 進入向量的特徵 (順序固定;改了就要 --recreate)
FEATURES = [
    "danceability", "energy", "valence", "acousticness", "instrumentalness",
    "liveness", "speechiness", "tempo", "loudness",
]
DIM = len(FEATURES)
_NS = uuid.UUID("6f1d1c52-3d0e-4b7a-9c43-5b2f0a1e7d10")  # 固定命名空間 -> song_id 對應固定的 point id


def enabled() -> bool:
    return bool(os.getenv("QDRANT_URL"))


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    url = os.environ["QDRANT_URL"]
    if url == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY"), timeout=15)


def point_id(song_id: str) -> str:
    """Qdrant 的 point id 只接受整數或 UUID,所以用 uuid5(song_id)。"""
    return str(uuid.uuid5(_NS, song_id.strip()))


# ----------------------------------------------------------------------------
# PostgreSQL -> 向量
# ----------------------------------------------------------------------------
FETCH_SQL = """
SELECT s.song_id, s.title, a.artist_name AS artist, s.year, s.popularity,
       s.danceability, s.energy, s.valence, s.acousticness, s.instrumentalness,
       s.liveness, s.speechiness, s.tempo, s.loudness,
       COALESCE((SELECT array_agg(g.genre ORDER BY g.genre_id)
                   FROM song_genres sg JOIN genres g ON g.genre_id = sg.genre_id
                  WHERE sg.song_id = s.song_id), '{}') AS genres
FROM songs s JOIN artists a ON a.artist_id = s.artist_id
ORDER BY s.song_id
"""


def build_vectors(rows: list[dict]) -> np.ndarray:
    """特徵 -> z-score 標準化 (缺值補平均,即標準化後的 0)。
    標準化是必要的:tempo 約 60~200、loudness 約 -20~0,不處理的話會完全蓋過 0~1 的特徵。"""
    X = np.array([[np.nan if r[f] is None else float(r[f]) for f in FEATURES] for r in rows])
    mean = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), mean, X)
    std = X.std(axis=0)
    return ((X - mean) / np.where(std == 0, 1, std)).astype(np.float32)


def sync(con, recreate: bool = False) -> int:
    """把資料庫裡的歌全部 upsert 進 Qdrant,並刪除資料庫已經沒有的歌。回傳筆數。"""
    client = get_client()
    with con.cursor() as cur:
        cur.execute(FETCH_SQL)
        rows = cur.fetchall()
    if not rows:
        return 0

    if recreate and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        )
        client.create_payload_index(COLLECTION, "genres", models.PayloadSchemaType.KEYWORD)

    vecs = build_vectors(rows)
    points = [
        models.PointStruct(
            id=point_id(r["song_id"]),
            vector=v.tolist(),
            payload={
                "song_id": r["song_id"].strip(),
                "title": r["title"],
                "artist": r["artist"],
                "genres": list(r["genres"]),
                "year": r["year"],
                "popularity": r["popularity"],
            },
        )
        for r, v in zip(rows, vecs)
    ]
    client.upsert(COLLECTION, points=points, wait=True)

    # 清掉過期的點 (資料庫已刪除的歌)
    keep = {p.id for p in points}
    stale, offset = [], None
    while True:
        batch, offset = client.scroll(COLLECTION, limit=256, offset=offset, with_payload=False)
        stale += [p.id for p in batch if str(p.id) not in keep]
        if offset is None:
            break
    if stale:
        client.delete(COLLECTION, points_selector=models.PointIdsList(points=stale), wait=True)
    return len(points)


# ----------------------------------------------------------------------------
# 查詢
# ----------------------------------------------------------------------------
def similar(song_id: str, limit: int = 10, genre: str | None = None) -> list[tuple[str, float]]:
    """以某首歌的向量找最相近的歌 (自己會被排除)。回傳 [(song_id, cosine), ...]。"""
    flt = None
    if genre:
        flt = models.Filter(must=[models.FieldCondition(key="genres", match=models.MatchValue(value=genre))])
    res = get_client().query_points(
        COLLECTION, query=point_id(song_id), limit=limit, query_filter=flt, with_payload=["song_id"]
    )
    return [(p.payload["song_id"], float(p.score)) for p in res.points]


def info() -> dict:
    c = get_client()
    if not c.collection_exists(COLLECTION):
        return {"collection": COLLECTION, "exists": False}
    return {"collection": COLLECTION, "exists": True, "points": c.count(COLLECTION).count}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--recreate", action="store_true", help="刪掉集合重建")
    ap.add_argument("--query", metavar="SONG_ID", help="同步後查詢這首歌的相似歌曲")
    a = ap.parse_args()
    if not enabled():
        raise SystemExit("請先設定環境變數 QDRANT_URL (與 QDRANT_API_KEY)")
    with db.connect() as con:
        n = sync(con, recreate=a.recreate)
    print(f"已同步 {n} 首歌到 Qdrant 集合 '{COLLECTION}':{info()}")
    if a.query:
        for sid, score in similar(a.query, 5):
            print(f"  {sid}  {score:.4f}")
