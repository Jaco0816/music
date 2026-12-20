#!/usr/bin/env python3
"""把 Model Registry 裡的冠軍模型匯出成獨立資料夾 (預設 model_export/),Docker 與第 9 章 BentoML 都用它。

    python export_model.py                       # models:/music-japanese-classifier@champion
    python export_model.py --name music-genre_group-classifier --alias champion
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import mlflow
from mlflow.artifacts import download_artifacts

HERE = Path(__file__).resolve().parent
DEFAULT_TRACKING_URI = "sqlite:///" + (HERE / "mlflow.db").as_posix()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--name", default="music-japanese-classifier")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--out", default=str(HERE / "model_export"))
    ap.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    a = ap.parse_args()

    mlflow.set_tracking_uri(a.tracking_uri)
    uri = f"models:/{a.name}@{a.alias}"
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    download_artifacts(artifact_uri=uri, dst_path=str(out))

    # 有些版本會多包一層資料夾,攤平到 out/ 直接看到 MLmodel
    if not (out / "MLmodel").exists():
        inner = next(p for p in out.rglob("MLmodel")).parent
        for item in inner.iterdir():
            shutil.move(str(item), str(out / item.name))
    info = mlflow.models.get_model_info(str(out))
    print(f"已匯出 {uri} -> {out}")
    print("signature:", info.signature)
    print("檔案:", ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
