"""資料庫連線與 schema 初始化 (PostgreSQL / psycopg 3)。

連線只靠一個環境變數 DATABASE_URL:
    本機:    postgresql://postgres:postgres@127.0.0.1:5432/music_db
    Render:  Dashboard 上 Postgres 的 Internal / External Database URL
             (render.yaml 會自動把 Internal URL 填進 Web Service)
"""
from __future__ import annotations

import os
from pathlib import Path

import psycopg
from psycopg.rows import dict_row

HERE = Path(__file__).resolve().parent
SCHEMA_FILE = HERE / "schema_postgres.sql"

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@127.0.0.1:5432/music_db")

# 刪除順序:子表在前
DROP_ORDER = [
    "user_events", "listening_history", "playlist_events", "users", "song_id_map",
    "song_genres", "genres", "song_artists", "songs", "artists",
]


def connect(dict_rows: bool = True) -> psycopg.Connection:
    """每次呼叫開新連線;dict_rows=True 時每列回傳 dict。"""
    kw = {"row_factory": dict_row} if dict_rows else {}
    return psycopg.connect(DATABASE_URL, **kw)


def apply_schema(con: psycopg.Connection, reset: bool = False) -> None:
    """建立資料表 (可重複執行)。reset=True 會先刪掉全部資料表!"""
    with con.cursor() as cur:
        if reset:
            cur.execute("DROP VIEW IF EXISTS v_songs")
            for t in DROP_ORDER:
                cur.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
        cur.execute(SCHEMA_FILE.read_text(encoding="utf-8"))
    con.commit()
