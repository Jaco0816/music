#!/usr/bin/env python3
"""測試已啟動的模型服務 (本機 mlflow models serve 或 Docker 容器)。只用標準函式庫。

    python test_endpoint.py                          # 預設 http://127.0.0.1:8080
    python test_endpoint.py http://127.0.0.1:5001
"""
import json
import sys
import urllib.error
import urllib.request

BASE = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8080"
COLS = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
        "liveness", "speechiness", "tempo", "loudness"]
# 兩首歌的音訊特徵 (數值取自歌單.csv 的 Spotify 資料)
GOOD = [[0.55, 0.85, 0.45, 0.05, 0.0, 0.15, 0.05, 150.0, -4.5],
        [0.70, 0.60, 0.80, 0.20, 0.0, 0.10, 0.04, 100.0, -6.0]]


def call(path, payload=None):
    req = urllib.request.Request(
        BASE + path, data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def show(title, status, body):
    print(f"\n[{title}] HTTP {status}\n  {body[:300]}")


show("健康檢查 /ping", *call("/ping"))
show("正確輸入 -> 預測", *call("/invocations", {"dataframe_split": {"columns": COLS, "data": GOOD}}))
show("缺少欄位 (signature 應擋下)", *call("/invocations", {"dataframe_split": {"columns": COLS[:-1], "data": [r[:-1] for r in GOOD]}}))
show("欄位型別錯誤 (字串)", *call("/invocations", {"dataframe_split": {"columns": COLS, "data": [["fast"] + GOOD[0][1:]]}}))
