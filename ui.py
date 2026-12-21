"""
音樂搜尋與推薦 —— Streamlit 使用者介面

執行 (需先啟動 API):
    pip install streamlit requests
    uvicorn app_postgres:app             # 終端機 1:啟動 API (或使用 Render 上已部署的網址)
    streamlit run ui.py                  # 終端機 2:開啟網頁介面

API 位址預設 http://127.0.0.1:8000,可在側邊欄修改,或用環境變數 MUSIC_API_URL 設定。
分類服務 (第 9 章 BentoML) 預設 http://127.0.0.1:3000,環境變數 MUSIC_CLASSIFIER_URL;
    需要時在 chapter9 資料夾執行: bentoml serve service:MusicClassifier
    沒開也不影響其他功能,只有每首歌的 🤖 預測按鈕不能用。
同時相容 app_mysql.py (字串 song_id) 與 main.py (整數 id)。
"""
from __future__ import annotations

import os
import re
from urllib.parse import quote

import requests
import streamlit as st
import streamlit.components.v1 as components

# 直接用 python 執行 (例如 VS Code 的執行鈕) 時,自動改用 `streamlit run` 啟動
if __name__ == "__main__":
    from streamlit.runtime import exists

    if not exists():
        import subprocess
        import sys

        raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", os.path.abspath(__file__), *sys.argv[1:]]))

DEFAULT_API = os.getenv("MUSIC_API_URL", os.getenv("MUSIC_API", "http://127.0.0.1:8000"))

CLASSIFIER_URL = os.getenv("MUSIC_CLASSIFIER_URL", "http://127.0.0.1:3000")
# 與 chapter8/labels.py 的 JAPANESE_KEYS 相同:曲風標籤含這些字就視為日系 (改規則時兩邊要一起改)
JAPANESE_KEYS = ("日本", "日系", "動漫", "vocaloid")
CLS_LABELS = {"japanese": "日系", "non_japanese": "非日系"}
UNSURE_BELOW = 0.6  # 預測信心低於這個值就顯示「不太確定」(門檻是經驗值,不是統計檢定出來的)

# 行為類型 -> (按鈕圖示, 說明)
EVENTS = {
    "like": ("❤️", "喜歡"),
    "play": ("▶️", "播放"),
    "skip": ("⏭️", "跳過"),
    "dislike": ("👎", "不喜歡"),
}
PART_LABELS = {"keyword": "與關鍵字相近", "content": "風格相似", "collaborative": "相似聽眾也聽", "popularity": "熱門度", "seed": "指定曲風"}

st.set_page_config(page_title="音樂搜尋與推薦", page_icon="🎵", layout="wide")

LISTS: dict | None = None  # 目前使用者的喜歡 / 不喜歡 / 跳過清單 (主程式每次重跑時載入;舊版 API 沒有則為 None)
STATUS: dict = {}          # song_id -> "like" / "dislike" / "skip"
LIST_LABELS = {"like": "❤️ 喜歡清單", "dislike": "👎 不喜歡清單", "skip": "⏭️ 跳過清單"}
BADGES = {"like": "❤️ ", "dislike": "👎 ", "skip": "⏭️ "}


# ----------------------------------------------------------------------------
# API 呼叫
# ----------------------------------------------------------------------------
class ApiError(Exception):
    def __init__(self, msg: str, unreachable: bool = False):
        super().__init__(msg)
        self.unreachable = unreachable


def api(method: str, path: str, **kw):
    base = st.session_state.get("api_url", DEFAULT_API).rstrip("/")
    try:
        r = requests.request(method, base + path, timeout=30, **kw)
    except requests.RequestException:
        raise ApiError(f"連不上 API ({base}),請先啟動 API (uvicorn app_postgres:app),或改用 Render 上的網址", unreachable=True)
    if r.status_code >= 400:
        raise ApiError(f"API 回應 {r.status_code}:{r.text[:200]}")
    return r.json()


def classifier(method: str, path: str, **kw):
    """呼叫第 9 章的 BentoML 服務。與 api() 分開,因為它是另一個獨立的服務。"""
    base = st.session_state.get("clf_url", CLASSIFIER_URL).rstrip("/")
    try:
        r = requests.request(method, base + path, timeout=15, **kw)
    except requests.RequestException:
        raise ApiError(
            f"連不上分類服務 ({base})。請在 chapter9 資料夾執行:bentoml serve service:MusicClassifier",
            unreachable=True,
        )
    if r.status_code >= 400:
        raise ApiError(f"分類服務回應 {r.status_code}:{r.text[:200]}")
    return r.json()


@st.cache_data(ttl=15, show_spinner=False)
def classifier_status(base: str) -> dict | None:
    """側邊欄用的快速檢查 (快取 15 秒,避免每次重跑畫面都等連線逾時)。連不上回傳 None。"""
    try:
        r = requests.post(base.rstrip("/") + "/model_info", json={}, timeout=2)
        return r.json() if r.status_code == 200 else None
    except (requests.RequestException, ValueError):
        return None


def sid_of(r: dict):
    return r.get("song_id", r.get("id"))


def genres_of(r: dict) -> list[str]:
    return r.get("genres") or r.get("tags") or ([r["genre"]] if r.get("genre") else [])


# ----------------------------------------------------------------------------
# 事件與狀態 (callback 在畫面重跑前執行,所以推薦會立刻反映最新行為)
# ----------------------------------------------------------------------------
def send_event(sid, etype: str, title: str) -> None:
    uid = quote(st.session_state.user_id, safe="")
    try:
        api("POST", f"/users/{uid}/events", json={"song_id": sid, "type": etype})
        icon, label = EVENTS[etype]
        st.toast(f"已記錄「{label}」:{title}", icon=icon)
    except ApiError as e:
        st.toast(f"記錄失敗:{e}", icon="⚠️")


def play_song(sid, title: str, artist: str, spotify_id: str | None, where: str) -> None:
    """▶️:在該首歌下方顯示播放器,同時記錄 play 行為給推薦參考。"""
    st.session_state.now_playing = {"sid": sid, "where": where, "title": title, "artist": artist, "spotify_id": spotify_id}
    send_event(sid, "play", title)


def remove_from_list(kind: str, sid, title: str) -> None:
    uid = quote(st.session_state.user_id, safe="")
    try:
        api("DELETE", f"/users/{uid}/lists/{kind}/{quote(str(sid), safe='')}")
        st.toast(f"已從{LIST_LABELS[kind][2:]}移出:{title}", icon="🗑")
    except ApiError as e:
        st.toast(f"移出失敗:{e}", icon="⚠️")


def load_lists() -> dict | None:
    try:
        return api("GET", f"/users/{quote(st.session_state.user_id, safe='')}/lists")
    except ApiError:
        return None  # main.py 版本沒有清單功能


def visible(results: list[dict]) -> list[dict]:
    """預設隱藏使用者跳過或不喜歡的歌;左側欄可勾選顯示。"""
    if st.session_state.get("show_hidden"):
        return results
    keep = [r for r in results if STATUS.get(sid_of(r)) not in ("skip", "dislike")]
    if len(results) > len(keep):
        st.caption(f"已隱藏 {len(results) - len(keep)} 首你跳過或不喜歡的歌(可在左側欄勾選顯示)")
    return keep


def open_classify(sid, where: str) -> None:
    st.session_state.classify_for = {"sid": sid, "where": where}


def close_classify() -> None:
    st.session_state.pop("classify_for", None)


def close_player() -> None:
    st.session_state.pop("now_playing", None)


def open_similar(sid, title: str) -> None:
    st.session_state.similar_for = {"id": sid, "title": title}


def close_similar() -> None:
    st.session_state.pop("similar_for", None)


def reload_db() -> None:
    try:
        res = api("POST", "/admin/reload")
        st.toast(f"已載入 {res['songs']} 首歌、{res['events']} 筆行為", icon="✅")
    except ApiError as e:
        st.toast(f"重新載入失敗:{e}", icon="⚠️")


# ----------------------------------------------------------------------------
# 元件
# ----------------------------------------------------------------------------
def render_song(r: dict, prefix: str, allow_similar: bool = True, list_kind: str | None = None) -> None:
    sid, title = sid_of(r), r.get("title", "")
    with st.container(border=True):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            album = f" · {r['album']}" if r.get("album") else ""
            year = f" · {r['year']}" if r.get("year") else ""
            badge = BADGES.get(STATUS.get(sid), "")
            st.markdown(f"{badge}**{title}**  \n{r.get('artist', '')}{album}{year}")
            genres = genres_of(r)
            if genres:
                st.caption(" ".join(f"`{g}`" for g in genres[:6]))
            feats = []
            if "similarity" in r:
                feats.append(f"相似度 {r['similarity']:.2f}")
            if r.get("added_at"):
                feats.append(f"加入於 {r['added_at']}")
            if r.get("popularity") is not None:
                feats.append(f"熱度 {r['popularity']:.0f}")
            for key, label in (("energy", "能量"), ("valence", "情緒"), ("danceability", "舞動")):
                if r.get(key) is not None:
                    feats.append(f"{label} {r[key]:.2f}")
            if r.get("tempo"):
                feats.append(f"{r['tempo']:.0f} BPM")
            st.caption(" · ".join(feats))
            if r.get("reason"):
                parts = r.get("score_parts") or {}
                detail = "、".join(f"{PART_LABELS.get(k, k)} {v:.2f}" for k, v in parts.items() if v)
                st.caption(f"💡 {r['reason']}" + (f"({detail})" if detail else ""))
        with right:
            # (圖示, 提示, callback, 參數, key 後綴)
            play = ("▶️", "播放", play_song, (sid, title, r.get("artist", ""), r.get("spotify_id"), prefix), "play")
            like = ("❤️", "喜歡" if not list_kind else "改為喜歡", send_event, (sid, "like", title), "like")
            skip = ("⏭️", "跳過(從清單隱藏,收進跳過清單)", send_event, (sid, "skip", title), "skip")
            dislike = ("👎", "不喜歡" if not list_kind else "改為不喜歡", send_event, (sid, "dislike", title), "dislike")
            if list_kind:  # 「我的清單」裡:播放 / 改標記 / 移出
                actions = [play]
                if list_kind != "like":
                    actions.append(like)
                if list_kind != "dislike":
                    actions.append(dislike)
                actions.append(("🗑", "移出清單", remove_from_list, (list_kind, sid, title), "rm"))
            else:
                actions = [like, play, skip, dislike]
            if allow_similar:
                actions.append(("🔎", "找相似的歌", open_similar, (sid, title), "sim"))
            actions.append(("🤖", "用模型預測日系 / 非日系 (第 9 章 BentoML)", open_classify, (sid, prefix), "cls"))
            for col, (icon, help_, cb, args, suffix) in zip(st.columns(len(actions)), actions):
                col.button(icon, key=f"{prefix}_{suffix}_{sid}", help=help_, on_click=cb, args=args, use_container_width=True)
        np_ = st.session_state.get("now_playing")
        if np_ and np_["sid"] == sid and np_["where"] == prefix:
            player_block(np_, f"{prefix}_{sid}")
        cf = st.session_state.get("classify_for")
        if cf and cf["sid"] == sid and cf["where"] == prefix:
            classify_block(r, f"{prefix}_{sid}")


def sidebar() -> None:
    with st.sidebar:
        st.header("設定")
        st.text_input("API 位址", value=DEFAULT_API, key="api_url")

        users: list[dict] = []
        try:
            users = api("GET", "/users", params={"limit": 50}).get("results", [])
        except ApiError as e:
            if e.unreachable:
                st.error(str(e))
                st.stop()  # API 沒開就不用往下畫,避免一頁重複的錯誤訊息

        # 只有一位使用者:取歌單加入最多的那位 (就是你);沒有資料時用固定名稱 "me"。也可用環境變數 MUSIC_USER_ID 指定
        uid = os.getenv("MUSIC_USER_ID") or (users[0]["user_id"] if users else "me")
        name = next((u.get("spotify_user_id") or u["user_id"][:8] for u in users if u["user_id"] == uid), uid)
        st.session_state.user_id = uid
        st.caption(f"👤 使用者:{name}")
        st.checkbox("顯示已跳過 / 不喜歡的歌", key="show_hidden", help="預設會從搜尋與熱門清單隱藏")

        try:  # 只有 app_mysql.py 有這兩個功能
            st.metric("曲庫歌曲數", api("GET", "/health")["songs"])
            st.button("🔄 重新載入資料庫", on_click=reload_db, help="重跑 load_to_mysql.py 之後按這裡重建索引")
        except ApiError:
            pass
        st.divider()
        st.text_input("分類服務位址 (BentoML)", value=CLASSIFIER_URL, key="clf_url",
                      help="第 9 章的模型服務。在 chapter9 執行 bentoml serve service:MusicClassifier")
        status = classifier_status(st.session_state.get("clf_url", CLASSIFIER_URL))
        if status:
            st.caption(f"🟢 分類服務連線中 · 模型 {status.get('bento_model', '?')}")
        else:
            st.caption("🔴 分類服務未啟動 (🤖 預測按鈕無法使用,其他功能不受影響)")
        st.divider()
        st.caption("❤️ 喜歡 · ▶️ 播放(開啟播放器) · ⏭️ 跳過(隱藏) · 👎 不喜歡 · 🔎 找相似 · 🤖 預測日系\n\n在「📁 我的清單」可查看、還原或改標記。")


def player_block(np_: dict, key: str) -> None:
    """顯示在被按下 ▶️ 的那張歌曲卡片裡,不會因為頁面太長而看不到。"""
    st.divider()
    head, close = st.columns([6, 1], vertical_alignment="center")
    head.markdown("🎧 **正在播放**")
    close.button("關閉", key=f"close_player_{key}", on_click=close_player)
    sp = np_.get("spotify_id")
    if not sp:
        st.warning("API 沒有回傳 spotify_id。請確認已換成新版 app_mysql.py,並重新啟動 API。")
        return
    if not re.fullmatch(r"[A-Za-z0-9]{22}", sp):  # 只接受合法的 Spotify ID
        st.warning(f"Spotify ID 格式不正確:{sp}")
        return
    components.html(
        f'<iframe src="https://open.spotify.com/embed/track/{sp}" width="100%" height="152" frameborder="0" '
        'allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" loading="lazy"></iframe>',
        height=160,
    )
    st.caption(f"Spotify ID:{sp} · 請按播放器上的 ▶ 開始播放;未登入 Spotify 只能試聽約 30 秒。")
    st.link_button("在 Spotify 開啟", f"https://open.spotify.com/track/{sp}")


def classify_block(r: dict, key: str) -> None:
    """顯示在被按下 🤖 的那張卡片裡:取得音訊特徵 -> 送給 BentoML 服務 -> 顯示預測與機率。"""
    sid = sid_of(r)
    st.divider()
    head, close = st.columns([6, 1], vertical_alignment="center")
    head.markdown("🤖 **模型預測:日系 vs 非日系**")
    close.button("關閉", key=f"close_cls_{key}", on_click=close_classify)
    try:
        feats = api("GET", f"/songs/{quote(str(sid), safe='')}/features")
    except ApiError as e:
        if "404" in str(e):
            st.warning("API 沒有 /songs/{id}/features 這個端點,請把新版 app_postgres.py 推上 GitHub 讓 Render 重新部署。")
        else:
            st.error(str(e))
        return
    cols = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
            "liveness", "speechiness", "tempo", "loudness"]
    missing = [c for c in cols if feats.get(c) is None]
    if missing:
        st.warning(f"這首歌缺少音訊特徵 ({', '.join(missing)}),無法預測。")
        return
    try:
        pred = classifier("POST", "/predict", json={"songs": [{"title": feats["title"], **{c: feats[c] for c in cols}}]})[0]
    except ApiError as e:
        st.error(str(e))
        return

    label, conf, probs = pred["label"], pred["confidence"], pred["probabilities"]
    if conf < UNSURE_BELOW:  # 信心太低時不要裝作有結論
        st.markdown(f"預測結果:**不太確定**(略偏{CLS_LABELS.get(label, label)},信心僅 {conf:.0%})")
        st.caption(f"信心低於 {UNSURE_BELOW:.0%} 時,模型的判斷跟擲硬幣差不多。")
    else:
        st.markdown(f"預測結果:**{CLS_LABELS.get(label, label)}**(信心 {conf:.0%})")
    for cls in ("japanese", "non_japanese"):
        st.progress(float(probs.get(cls, 0.0)), text=f"{CLS_LABELS[cls]} {probs.get(cls, 0.0):.0%}")

    # 與資料庫的曲風標籤對照:標籤含「日本 / 日系 / 動漫 / vocaloid」即視為日系
    genres = genres_of(r)
    tag_text = " ".join(genres)
    if not genres or genres == ["unknown"]:
        st.caption("📭 這首歌沒有曲風標籤,無法對照。這類歌才是模型真正派得上用場的地方。")
    else:
        truth = "japanese" if any(k in tag_text for k in JAPANESE_KEYS) else "non_japanese"
        if truth == label:
            st.success(f"與曲風標籤一致({CLS_LABELS[truth]})")
        else:
            st.warning(f"與曲風標籤不一致:標籤顯示{CLS_LABELS[truth]}")
    st.caption(
        "⚠️ 這個模型是用曲庫裡有標籤的歌訓練的,所以對這些歌的「一致」不代表對新歌也準;"
        "交叉驗證的 macro-F1 約 0.66 (亂猜約 0.40),請當作參考。"
    )


def show_similar() -> None:
    s = st.session_state.get("similar_for")
    if not s:
        return
    with st.container(border=True):
        head, close = st.columns([6, 1], vertical_alignment="center")
        head.subheader(f"🔎 與《{s['title']}》相似的歌曲")
        close.button("關閉", key="close_similar", on_click=close_similar)
        try:
            results = api("GET", f"/songs/{quote(str(s['id']), safe='')}/similar", params={"limit": 6})["results"]
        except ApiError as e:
            st.error(str(e))
            return
        if not results:
            st.info("找不到相似的歌曲。")
        for r in results:
            render_song(r, "sim", allow_similar=False)


# ----------------------------------------------------------------------------
# 分頁
# ----------------------------------------------------------------------------
def show_recs(req: dict, prefix: str) -> None:
    """依條件向 API 要推薦並顯示 (req: kw / limit / diversity / seeds / include_seen)。"""
    params: dict = {"limit": req["limit"], "diversity": req["diversity"], "include_seen": str(req["include_seen"]).lower()}
    if req.get("kw"):
        params["q"] = req["kw"]
    if req.get("seeds"):
        params["seed_genres"] = req["seeds"]
    url = f"/users/{quote(st.session_state.user_id, safe='')}/recommendations"
    data = api("GET", url, params=params)
    if req.get("kw") and "seeds" in data and not data["seeds"]:
        st.warning(f"找不到符合「{req['kw']}」的歌曲,無法依它推薦,換個關鍵字試試。")
        return
    results = data["results"]
    if not results and not req["include_seen"] and data.get("seen_count"):
        # 沒有「新」的歌可推薦 -> 自動改為依口味排序使用者自己的歌,並說明原因
        st.info(
            f"你已經加入或聽過 {data['seen_count']} 首歌(曲庫共 {data.get('total_songs', '?')} 首),"
            "沒有新的歌可以推薦,所以改為包含你自己的歌曲一起排序。"
        )
        params["include_seen"] = "true"
        data = api("GET", url, params=params)
        results = data["results"]
    if req.get("kw") and data.get("seeds"):
        st.caption("依據搜尋到的:" + "、".join(f"《{t}》" for t in data["seeds"]) + " → 推薦風格相近的歌")
    if not results:
        st.info("目前沒有可推薦的歌曲。可能是全部歌曲都被你跳過或標為不喜歡了,可到「📁 我的清單」還原。")
        return
    for r in results:
        render_song(r, prefix)


def search_tab() -> None:
    # 不用表單:輸入後按 Enter 或點一下輸入框外面就會搜尋。只打一部分文字也找得到 (含字詞中間的片段)
    c1, c2, c3 = st.columns([4, 2, 1])
    q = c1.text_input("關鍵字", key="f_q", placeholder="輸入歌名、歌手、專輯或曲風的一部分,例如:周杰、cold、play").strip()
    genre = c2.text_input("曲風過濾(選填)", key="f_genre", placeholder="例如 pop").strip()
    limit = int(c3.number_input("筆數", 1, 50, 10, key="f_limit"))
    if not q:
        st.caption("輸入部分文字後按 Enter(或點一下輸入框外面)即可搜尋;支援中文、拼字錯誤與字中間的片段。")
        return
    params = {"q": q, "limit": limit}
    if genre:
        params["genre"] = genre
    raw = api("GET", "/search", params=params)["results"]
    if not raw:
        st.warning(f"找不到符合「{q}」的歌曲,換個關鍵字試試。")
        return
    results = visible(raw)
    if not results:
        st.info("符合的歌曲都已被你跳過或標為不喜歡。")
        return
    st.caption(f"共 {len(results)} 筆結果")
    st.button(f"✨ 依「{q}」推薦相近的歌", key="search_rec_btn", type="primary",
              on_click=lambda: st.session_state.update(search_rec=q))
    if st.session_state.get("search_rec") == q:
        with st.container(border=True):
            head, close = st.columns([6, 1], vertical_alignment="center")
            head.subheader(f"✨ 與「{q}」相近的推薦")
            close.button("收起", key="close_search_rec", on_click=lambda: st.session_state.pop("search_rec", None))
            show_recs({"kw": q, "limit": 8, "diversity": 0.3, "seeds": [], "include_seen": False}, "sr")
    for r in results:
        render_song(r, "s")


def rec_tab() -> None:
    with st.form("rec_form"):
        kw = st.text_input("關鍵字(選填)", key="rec_kw",
                           placeholder="輸入歌名、歌手或曲風的一部分,推薦相近的歌;留空則依你的喜好推薦")
        c1, c2 = st.columns(2)
        limit = c1.slider("推薦數量", 5, 30, 10, key="rec_limit")
        diversity = c2.slider("多樣性", 0.0, 1.0, 0.3, 0.1, key="rec_div", help="0 = 只看相關性;1 = 盡量讓風格分散")
        include_seen = st.checkbox(
            "也推薦我歌單裡 / 聽過的歌", key="incl_seen",
            help="預設只推薦你還沒加入或聽過的歌。曲庫就是你自己的歌單時,可能沒有新歌可推薦,勾選後會一起排序。",
        )
        go = st.form_submit_button("✨ 推薦", type="primary")
    if go:  # 結果依條件記在 session_state,按 ❤️ 等按鈕造成重跑時仍保留並即時更新
        st.session_state.rec_req = {
            "kw": kw.strip(), "limit": limit, "diversity": diversity, "include_seen": include_seen, "seeds": [],
        }
    req = st.session_state.get("rec_req")
    if not req:
        st.caption("設定好條件後按「✨ 推薦」。留空關鍵字會依你的喜好推薦;輸入關鍵字(只要一部分就行)會推薦與它風格相近的歌。")
        return
    show_recs(req, "r")


def popular_tab() -> None:
    limit = st.slider("顯示數量", 5, 30, 10, key="pop_limit")
    raw = api("GET", "/popular", params={"limit": limit})["results"]
    if not raw:
        st.info("曲庫目前沒有歌曲。")
    for r in visible(raw):
        render_song(r, "p")


def lists_tab() -> None:
    kind = st.radio(
        "清單", list(LIST_LABELS), key="list_kind", horizontal=True,
        format_func=lambda k: f"{LIST_LABELS[k]}({len(LISTS[k])})",
    )
    tips = {
        "like": "你按過 ❤️ 的歌,推薦會更偏向這類風格。標為「不喜歡」會自動從這裡移走。",
        "dislike": "你按過 👎 的歌,會從搜尋、熱門與推薦中隱藏,推薦也會避開類似風格。",
        "skip": "你按過 ⏭️ 的歌(尚未標記喜歡或不喜歡),只是暫時不想看到。",
    }
    st.caption(tips[kind])
    items = LISTS[kind]
    if not items:
        st.info("這個清單目前是空的。")
    for r in items:
        render_song(r, f"l{kind}", list_kind=kind)


# ----------------------------------------------------------------------------
# 主程式
# ----------------------------------------------------------------------------
st.title("🎵 音樂搜尋與推薦")
sidebar()
LISTS = load_lists()
STATUS = {sid_of(r): k for k in ("skip", "dislike", "like") for r in (LISTS or {}).get(k, [])}  # like 優先
show_similar()

pages = [("🔍 搜尋", search_tab), ("✨ 為你推薦", rec_tab), ("🔥 熱門", popular_tab)]
if LISTS is not None:
    pages.append(("📁 我的清單", lists_tab))
for tab, (_, fn) in zip(st.tabs([name for name, _ in pages]), pages):
    with tab:
        try:
            fn()
        except ApiError as e:
            st.error(str(e))