"""
音樂搜尋與推薦 API (FastAPI)

搜尋:   BM25 (欄位加權) + 前綴匹配 + 模糊匹配(拼字容錯) + 中文 unigram/bigram 斷詞
推薦:   內容相似度 (音訊特徵 + 曲風 + 標籤)
        + Item-Item 協同過濾 (使用者行為)
        + 熱門度 (冷啟動)
        + 時間衰減的使用者興趣向量
        + MMR 多樣性重排

執行:
    pip install fastapi uvicorn numpy
    uvicorn main:app --reload
    打開 http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import math
import re
import time
import difflib
from collections import Counter, defaultdict
from threading import RLock
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------
# 資料模型
# ----------------------------------------------------------------------------


class SongIn(BaseModel):
    title: str
    artist: str
    album: str = ""
    genre: str
    tags: list[str] = []
    year: int = 2020
    popularity: float = Field(50, ge=0, le=100)  # 目錄熱度 0-100
    # 音訊特徵 (0-1, tempo 為 BPM)
    danceability: float = Field(0.5, ge=0, le=1)
    energy: float = Field(0.5, ge=0, le=1)
    valence: float = Field(0.5, ge=0, le=1)  # 情緒正向程度
    acousticness: float = Field(0.5, ge=0, le=1)
    instrumentalness: float = Field(0.0, ge=0, le=1)
    tempo: float = Field(100, ge=30, le=250)


class Song(SongIn):
    id: int


EventType = Literal["play", "complete", "like", "skip", "dislike"]
EVENT_WEIGHT: dict[str, float] = {
    "play": 1.0,
    "complete": 2.0,
    "like": 3.0,
    "skip": -1.0,
    "dislike": -3.0,
}
HALF_LIFE_DAYS = 30.0  # 行為權重半衰期


class EventIn(BaseModel):
    song_id: int
    type: EventType
    ts: float | None = None  # unix 秒,預設為現在


# ----------------------------------------------------------------------------
# 斷詞
# ----------------------------------------------------------------------------

_SEG = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英數字以單字切分;中文用 unigram + bigram,不需外部斷詞套件。"""
    tokens: list[str] = []
    for m in _SEG.finditer(text.lower()):
        seg = m.group()
        if "\u4e00" <= seg[0] <= "\u9fff":
            tokens.extend(seg)  # unigram
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))  # bigram
        else:
            tokens.append(seg)
    return tokens


# ----------------------------------------------------------------------------
# 搜尋引擎 (BM25)
# ----------------------------------------------------------------------------

FIELD_WEIGHTS = {"title": 3.0, "artist": 2.0, "album": 1.0, "tags": 1.0, "genre": 1.0}


class SearchEngine:
    K1, B = 1.4, 0.75
    MIN_RATIO = 0.3  # 相對於最高分的最低門檻

    def __init__(self, songs: list[Song]):
        self.songs = songs
        self.inv: dict[str, dict[int, float]] = defaultdict(dict)  # term -> {doc: weighted tf}
        self.dl = np.zeros(len(songs))
        for d, s in enumerate(songs):
            tf: Counter[str] = Counter()
            fields = {
                "title": s.title,
                "artist": s.artist,
                "album": s.album,
                "tags": " ".join(s.tags),
                "genre": s.genre,
            }
            for name, text in fields.items():
                for t in tokenize(text):
                    tf[t] += FIELD_WEIGHTS[name]
            for t, f in tf.items():
                self.inv[t][d] = f
            self.dl[d] = sum(tf.values())
        n = len(songs)
        self.avgdl = float(self.dl.mean()) if n else 1.0
        self.idf = {
            t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.inv.items()
        }
        self.vocab = list(self.inv)
        self._texts = [f"{s.title} {s.artist} {s.album} {' '.join(s.tags)} {s.genre}".lower() for s in songs]

    def _expand(self, term: str) -> list[tuple[str, float]]:
        """精確 > 前綴 > 模糊,回傳 (詞, 權重)。"""
        if term in self.inv:
            return [(term, 1.0)]
        out: list[tuple[str, float]] = []
        if len(term) >= 2 and term.isascii():
            out = [(v, 0.6) for v in self.vocab if v.startswith(term)][:20]
        if not out and term.isascii() and len(term) >= 4:
            for v in difflib.get_close_matches(term, self.vocab, n=3, cutoff=0.75):
                ratio = difflib.SequenceMatcher(None, term, v).ratio()
                out.append((v, 0.5 * ratio))
        return out

    def search(self, query: str, limit: int = 10, genre: str | None = None) -> list[tuple[Song, float]]:
        scores: dict[int, float] = defaultdict(float)
        for qt in tokenize(query):
            for term, w in self._expand(qt):
                idf = self.idf[term]
                for d, tf in self.inv[term].items():
                    norm = tf * (self.K1 + 1) / (tf + self.K1 * (1 - self.B + self.B * self.dl[d] / self.avgdl))
                    scores[d] += w * idf * norm
        q = query.strip().lower()
        # 子字串命中:只輸入一部分 (甚至是字中間的片段,如 play -> Coldplay) 也找得到
        sub = []
        if len(q) >= 2 or (q and "\u4e00" <= q[0] <= "\u9fff"):
            sub = [d for d, t in enumerate(self._texts) if q in t]
        if not scores and not sub:
            return []
        top = max(scores.values()) if scores else 1.0
        for d in sub:  # 保證子字串命中的歌不會被相對分數門檻濾掉
            scores[d] = max(scores.get(d, 0.0), 0.5 * top)
        top = max(scores.values())
        ranked = []
        for d, sc in scores.items():
            if sc / top < self.MIN_RATIO:  # 只靠單字(如「美」)沾到邊的雜訊,分數遠低於最佳結果,直接剔除
                continue
            s = self.songs[d]
            if genre and s.genre.lower() != genre.lower():
                continue
            final = sc / top  # 正規化到 0-1
            if q == s.title.lower():
                final += 1.0  # 標題完全相符
            elif q in s.title.lower() or q in s.artist.lower():
                final += 0.3  # 子字串命中
            final += 0.1 * s.popularity / 100  # 小幅熱度加成,打破同分
            ranked.append((s, final))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:limit]


# ----------------------------------------------------------------------------
# 推薦引擎
# ----------------------------------------------------------------------------


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1, n)


def _minmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = x.min(), x.max()
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


class Recommender:
    W_NUM, W_GENRE, W_TAG = 0.6, 1.0, 0.8

    def __init__(self, songs: list[Song]):
        self.songs = songs
        self.idx = {s.id: i for i, s in enumerate(songs)}
        self.events: dict[str, list[tuple[int, str, float]]] = defaultdict(list)  # user -> (idx, type, ts)
        self.play_counts = np.zeros(len(songs))
        self._cf_cache: np.ndarray | None = None
        self._build_content_matrix()

    # ---------- 內容特徵 ----------
    def _build_content_matrix(self) -> None:
        S = self.songs
        if not S:
            self.V, self.genres = np.zeros((0, 0)), []
            return
        num = np.array(
            [[s.danceability, s.energy, s.valence, s.acousticness, s.instrumentalness, s.tempo / 200] for s in S]
        )
        std = num.std(axis=0)
        num = (num - num.mean(axis=0)) / np.where(std == 0, 1, std)  # 標準化,避免全為正值導致相似度都偏高
        num = num / math.sqrt(num.shape[1])

        genres = sorted({s.genre for s in S})
        g_idx = {g: i for i, g in enumerate(genres)}
        G = np.zeros((len(S), len(genres)))
        tags = sorted({t for s in S for t in s.tags})
        t_idx = {t: i for i, t in enumerate(tags)}
        T = np.zeros((len(S), len(tags)))
        for i, s in enumerate(S):
            G[i, g_idx[s.genre]] = 1
            for t in s.tags:
                T[i, t_idx[t]] = 1 / math.sqrt(max(len(s.tags), 1))

        self.V = _l2(np.hstack([num * self.W_NUM, G * self.W_GENRE, T * self.W_TAG]))
        self.genres = genres

    # ---------- 行為 ----------
    def add_event(self, user_id: str, song_id: int, etype: str, ts: float | None) -> None:
        i = self.idx[song_id]
        self.events[user_id].append((i, etype, ts or time.time()))
        if etype in ("play", "complete", "like"):
            self.play_counts[i] += 1
        self._cf_cache = None

    def reset_user(self, user_id: str) -> None:
        """清掉某位使用者的全部行為 (之後可從資料庫重播,用於清單異動後重建)。"""
        for i, etype, _ in self.events.pop(user_id, []):
            if etype in ("play", "complete", "like"):
                self.play_counts[i] = max(self.play_counts[i] - 1, 0)
        self._cf_cache = None

    def _user_weights(self, user_id: str) -> np.ndarray:
        """使用者對每首歌的有號權重 (含時間衰減)。"""
        w = np.zeros(len(self.songs))
        now = time.time()
        for i, etype, ts in self.events.get(user_id, []):
            decay = 0.5 ** (max(now - ts, 0) / 86400 / HALF_LIFE_DAYS)
            w[i] += EVENT_WEIGHT[etype] * decay
        return w

    # ---------- 協同過濾: item-item cosine ----------
    def _item_sim(self) -> np.ndarray | None:
        if self._cf_cache is not None:
            return self._cf_cache
        users = list(self.events)
        if len(users) < 2:
            return None
        R = np.vstack([np.log1p(np.clip(self._user_weights(u), 0, None)) for u in users])
        Rn = R / np.where((norm := np.linalg.norm(R, axis=0)) == 0, 1, norm)
        S = Rn.T @ Rn
        np.fill_diagonal(S, 0)
        self._cf_cache = S
        return S

    # ---------- 熱門度 ----------
    def _popularity(self) -> np.ndarray:
        catalog = np.array([s.popularity for s in self.songs]) / 100
        plays = _minmax(np.log1p(self.play_counts))
        return 0.6 * catalog + 0.4 * plays

    # ---------- 相似歌曲 ----------
    def similar(self, song_id: int, limit: int) -> list[tuple[int, float]]:
        i = self.idx[song_id]
        content = self.V @ self.V[i]
        S = self._item_sim()
        score = 0.7 * _minmax(content) + 0.3 * _minmax(S[i]) if S is not None else _minmax(content)
        score[i] = -np.inf
        top = [int(j) for j in np.argsort(-score)[:limit] if np.isfinite(score[j])]  # 排除自己
        return [(j, float(content[j])) for j in top]

    # ---------- 個人化推薦 ----------
    def recommend(
        self,
        user_id: str,
        limit: int = 10,
        diversity: float = 0.3,
        seed_genres: list[str] | None = None,
        include_seen: bool = False,
    ) -> list[dict]:
        if not self.songs:
            return []
        n = len(self.songs)
        w = self._user_weights(user_id)
        seen = {i for i, _, _ in self.events.get(user_id, [])}
        if include_seen:  # 曲庫本身就是使用者的歌單時,「沒聽過的歌」可能是 0 首;改成只排除跳過 / 不喜歡的歌
            seen = {i for i, t, _ in self.events.get(user_id, []) if t in ("skip", "dislike")}
        pop = self._popularity()
        pos = np.clip(w, 0, None)
        has_history = pos.sum() > 0

        comps: dict[str, np.ndarray] = {"popularity": _minmax(pop)}
        if has_history:
            # 使用者興趣向量: 以行為權重加總歌曲特徵 (負向行為會把向量推離該類型)
            u = _l2((w[:, None] * self.V).sum(axis=0, keepdims=True))[0]
            comps["content"] = _minmax(self.V @ u)
            S = self._item_sim()
            if S is not None:
                comps["collaborative"] = _minmax(S @ pos)
            mix = {"content": 0.5, "collaborative": 0.35, "popularity": 0.15}
            if "collaborative" not in comps:  # 沒有足夠使用者時,把 CF 權重轉給內容
                mix = {"content": 0.85, "popularity": 0.15}
        else:
            # 冷啟動: 熱門度 + 使用者指定的偏好曲風
            mix = {"popularity": 1.0}
            if seed_genres:
                gset = {g.lower() for g in seed_genres}
                comps["seed"] = np.array(
                    [1.0 if (s.genre.lower() in gset or any(t.lower() in gset for t in s.tags)) else 0.0 for s in self.songs]
                )
                mix = {"popularity": 0.4, "seed": 0.6}

        final = sum(mix[k] * comps[k] for k in mix)
        final = np.asarray(final, dtype=float)
        for i in seen:
            final[i] = -np.inf

        # 取較大候選池後做 MMR 多樣性重排
        pool = [int(i) for i in np.argsort(-final)[: max(limit * 5, 30)] if np.isfinite(final[i])]
        chosen = self._mmr(pool, final, limit, lam=1 - diversity)

        results = []
        liked = [int(i) for i in np.argsort(-pos)[:5] if pos[i] > 0]
        for i in chosen:
            parts = {k: round(float(mix[k] * comps[k][i]), 4) for k in mix}
            results.append({"idx": i, "score": float(final[i]), "parts": parts, "reason": self._reason(i, parts, liked)})
        return results

    def recommend_from_seeds(
        self, user_id: str, seed_idx: list[int], limit: int = 10, diversity: float = 0.3, include_seen: bool = False
    ) -> list[dict]:
        """以關鍵字搜尋到的歌 (seed) 為中心,推薦風格相近的歌;使用者有歷史紀錄時再混入個人口味。"""
        if not self.songs or not seed_idx:
            return []
        n = len(self.songs)
        q = _l2(self.V[seed_idx].mean(axis=0, keepdims=True))[0]
        comps = {"keyword": _minmax(self.V @ q), "popularity": _minmax(self._popularity())}
        S = self._item_sim()
        if S is not None:
            cf = S[:, seed_idx].sum(axis=1)
            if cf.max() > 0:
                comps["collaborative"] = _minmax(cf)
        w = self._user_weights(user_id)
        if np.clip(w, 0, None).sum() > 0:
            u = _l2((w[:, None] * self.V).sum(axis=0, keepdims=True))[0]
            comps["content"] = _minmax(self.V @ u)
        mix = {"keyword": 0.6, "content": 0.2, "collaborative": 0.1, "popularity": 0.1}
        mix = {k: v for k, v in mix.items() if k in comps}
        total = sum(mix.values())
        mix = {k: v / total for k, v in mix.items()}
        final = np.asarray(sum(mix[k] * comps[k] for k in mix), dtype=float)
        events = self.events.get(user_id, [])
        excluded = {i for i, t, _ in events if t in ("skip", "dislike")} if include_seen else {i for i, _, _ in events}
        for i in excluded | set(seed_idx):
            final[i] = -np.inf
        pool = [int(i) for i in np.argsort(-final)[: max(limit * 5, 30)] if np.isfinite(final[i])]
        out = []
        for i in self._mmr(pool, final, limit, lam=1 - diversity):
            best = max(seed_idx, key=lambda j: float(self.V[i] @ self.V[j]))
            parts = {k: round(float(mix[k] * comps[k][i]), 4) for k in mix}
            out.append({"idx": i, "score": float(final[i]), "parts": parts,
                        "reason": f"與你搜尋的《{self.songs[best].title}》風格相近"})
        return out

    def _mmr(self, pool: list[int], rel: np.ndarray, k: int, lam: float) -> list[int]:
        if not pool:
            return []
        r = rel.copy()
        finite = np.isfinite(r)
        r[finite] = _minmax(r[finite])
        selected: list[int] = []
        remaining = list(pool)
        while remaining and len(selected) < k:
            if not selected:
                best = max(remaining, key=lambda i: r[i])
            else:
                sel = self.V[selected]
                best = max(remaining, key=lambda i: lam * r[i] - (1 - lam) * float((sel @ self.V[i]).max()))
            selected.append(best)
            remaining.remove(best)
        return selected

    def _reason(self, i: int, parts: dict[str, float], liked: list[int]) -> str:
        top = max(parts, key=parts.get)
        if i in liked:
            return "你喜歡的歌曲,依你的口味排序"
        if top == "content" and liked:
            j = max(liked, key=lambda j: float(self.V[i] @ self.V[j]))
            return f"風格與你喜歡的《{self.songs[j].title}》相近"
        if top == "collaborative":
            return "喜好相似的聽眾也常聽這首"
        if top == "seed":
            return f"符合你選擇的曲風:{self.songs[i].genre}"
        return "目前的熱門歌曲"


# ----------------------------------------------------------------------------
# 全域狀態 + FastAPI
# ----------------------------------------------------------------------------


class Store:
    def __init__(self) -> None:
        self.lock = RLock()
        self.songs: list[Song] = []  # 起始為空,用 POST /songs 新增 (或改用 app_mysql.py 從資料庫載入)
        self.search = SearchEngine(self.songs)
        self.rec = Recommender(self.songs)

    def add_song(self, s: SongIn) -> Song:
        with self.lock:
            song = Song(id=max((x.id for x in self.songs), default=0) + 1, **s.model_dump())
            self.songs.append(song)
            old_events, old_counts = self.rec.events, self.rec.play_counts
            self.search = SearchEngine(self.songs)
            self.rec = Recommender(self.songs)
            self.rec.events = old_events  # 事件以索引儲存,新增在尾端不影響舊索引
            self.rec.play_counts[: len(old_counts)] = old_counts
            return song


store = Store()
app = FastAPI(title="Music Search & Recommendation API", version="1.0.0")


def _song_or_404(song_id: int) -> Song:
    i = store.rec.idx.get(song_id)
    if i is None:
        raise HTTPException(404, f"song {song_id} not found")
    return store.songs[i]


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, description="關鍵字:歌名/歌手/專輯/標籤,支援中文與拼字容錯"),
    limit: int = Query(10, ge=1, le=50),
    genre: str | None = None,
):
    """BM25 全文搜尋。"""
    hits = store.search.search(q, limit, genre)
    return {"query": q, "count": len(hits), "results": [{**s.model_dump(), "score": round(sc, 4)} for s, sc in hits]}


@app.get("/songs/{song_id}")
def get_song(song_id: int):
    return _song_or_404(song_id)


@app.post("/songs", status_code=201)
def add_song(song: SongIn):
    """新增歌曲並重建索引 (示範用;正式環境建議增量更新或離線批次建索引)。"""
    return store.add_song(song)


@app.get("/songs/{song_id}/similar")
def similar(song_id: int, limit: int = Query(10, ge=1, le=50)):
    """相似歌曲 (內容特徵為主,協同過濾為輔)。"""
    _song_or_404(song_id)
    with store.lock:
        out = store.rec.similar(song_id, limit)
    return {"song_id": song_id, "results": [{**store.songs[j].model_dump(), "similarity": round(sim, 4)} for j, sim in out]}


@app.post("/users/{user_id}/events", status_code=201)
def add_event(user_id: str, ev: EventIn):
    """記錄使用者行為:play / complete / like / skip / dislike。"""
    _song_or_404(ev.song_id)
    with store.lock:
        store.rec.add_event(user_id, ev.song_id, ev.type, ev.ts)
    return {"ok": True}


@app.get("/users/{user_id}/recommendations")
def recommendations(
    user_id: str,
    limit: int = Query(10, ge=1, le=50),
    diversity: float = Query(0.3, ge=0, le=1, description="0=純相關性, 1=最大多樣性"),
    seed_genres: list[str] | None = Query(None, description="冷啟動時的偏好曲風"),
):
    """個人化推薦 (混合式 + MMR 多樣性)。"""
    with store.lock:
        recs = store.rec.recommend(user_id, limit, diversity, seed_genres)
    return {
        "user_id": user_id,
        "results": [
            {**store.songs[r["idx"]].model_dump(), "score": round(r["score"], 4), "reason": r["reason"], "score_parts": r["parts"]}
            for r in recs
        ],
    }


@app.get("/popular")
def popular(limit: int = Query(10, ge=1, le=50)):
    with store.lock:
        pop = store.rec._popularity()
    return {"results": [{**store.songs[i].model_dump(), "score": round(float(pop[i]), 4)} for i in np.argsort(-pop)[:limit]]}


if __name__ == "__main__":  # 直接 python 執行 / 按 VS Code 執行鈕時啟動伺服器
    import uvicorn

    print("API 啟動中,請開啟 http://127.0.0.1:8000/docs (按 Ctrl+C 結束)")
    uvicorn.run(app, host="127.0.0.1", port=8000)