#!/usr/bin/env python3
"""
第 8 章:用 MLflow Tracking + Model Signature 訓練音樂分類模型。

流程
  1. 讀資料 (CSV 或 PostgreSQL) -> 9 個音訊特徵 + 標籤
  2. 一個「父 run」代表這次比較實驗,底下每個候選模型是一個「子 run」:
       - log_params   模型與超參數
       - log_metrics  重複分層交叉驗證的 accuracy / macro-F1 / ROC-AUC (含標準差)
       - log_figure   混淆矩陣、特徵重要度;log_text 分類報告
       - log_model    以全部有標籤資料重訓後的模型,附 signature 與 input_example
  3. 以 cv_f1_macro 選出最佳 (排除基準線),註冊到 Model Registry 並設 alias「champion」

用法 (在 chapter8 資料夾內):
    pip install -r requirements-ml.txt
    python train.py                         # 預設:日系 vs 非日系,讀 ../歌單.csv
    python train.py --target genre_group    # 四分類 (比較用)
    python train.py --source postgres       # 改讀第 7 章的資料庫 (需 DATABASE_URL)
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # 看結果:http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from labels import FEATURES, TARGETS, labeled_xy, load_dataset

HERE = Path(__file__).resolve().parent
DEFAULT_TRACKING_URI = "sqlite:///" + (HERE / "mlflow.db").as_posix()
ARTIFACT_ROOT = (HERE / "mlartifacts").as_uri()
TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]  # 只放行這一個型別,不要整批信任


def candidates(seed: int) -> list[tuple[str, str, dict, Pipeline]]:
    """(run 名稱, 模型類型, 超參數, 完整 pipeline)。標準化放進 pipeline,
    所以記錄下來的模型吃「原始特徵」,signature 與線上輸入一致。"""
    def pipe(clf):
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    out = [("baseline_most_frequent", "dummy", {"strategy": "most_frequent"},
            pipe(DummyClassifier(strategy="most_frequent")))]
    for C in (0.1, 1.0, 10.0):
        hp = {"C": C, "class_weight": "balanced", "max_iter": 2000}
        out.append((f"logreg_C{C}", "logistic_regression", hp, pipe(LogisticRegression(**hp))))
    for depth in (3, None):
        hp = {"n_estimators": 200, "max_depth": depth, "class_weight": "balanced", "random_state": seed}
        out.append((f"rf_depth{depth}", "random_forest", hp, pipe(RandomForestClassifier(**hp))))
    return out


def plot_confusion(model, X, y, seed: int):
    """用 5 折交叉驗證的「預測」畫混淆矩陣 (每首歌都是被沒看過它的模型預測)。"""
    pred = cross_val_predict(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix (5-fold CV predictions)")
    fig.tight_layout()
    return fig, classification_report(y, pred, zero_division=0)


def plot_importance(model):
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp, label = clf.feature_importances_, "feature importance"
    elif hasattr(clf, "coef_"):
        imp, label = np.abs(clf.coef_).mean(axis=0), "mean |coefficient| (standardized)"
    else:
        return None
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(np.array(FEATURES)[order], imp[order])
    ax.set_title(label)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--target", choices=TARGETS, default="japanese")
    ap.add_argument("--source", choices=("csv", "postgres"), default="csv")
    ap.add_argument("--csv", help="CSV 路徑 (預設 ../歌單.csv)")
    ap.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    ap.add_argument("--experiment", help="實驗名稱 (預設 music-<target>)")
    ap.add_argument("--model-name", help="Model Registry 名稱 (預設 music-<target>-classifier)")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3, help="交叉驗證重複次數 (資料很少,多重複比較穩定)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-register", action="store_true", help="只記錄,不註冊最佳模型")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)

    exp_name = a.experiment or f"music-{a.target}"
    reg_name = a.model_name or f"music-{a.target}-classifier"

    # ---- 資料 --------------------------------------------------------------
    df = load_dataset(a.source, a.csv)
    X, y, dropped = labeled_xy(df, a.target)
    counts = y.value_counts().to_dict()
    print(f"資料 {len(df)} 首,可用 {len(X)} 首,排除 {len(dropped)} 首 (沒有標籤)。類別分布: {counts}")
    if min(counts.values()) < a.splits:
        raise SystemExit(f"最小類別只有 {min(counts.values())} 筆,少於 --splits={a.splits},請調小 --splits")

    # ---- MLflow 設定 -------------------------------------------------------
    mlflow.set_tracking_uri(a.tracking_uri)
    client = MlflowClient()
    if client.get_experiment_by_name(exp_name) is None:
        client.create_experiment(exp_name, artifact_location=ARTIFACT_ROOT + f"/{exp_name}")
    mlflow.set_experiment(exp_name)

    cv = RepeatedStratifiedKFold(n_splits=a.splits, n_repeats=a.repeats, random_state=a.seed)
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro"}
    if y.nunique() == 2:
        scoring["roc_auc"] = "roc_auc"
    majority = max(counts.values()) / len(y)

    results: list[dict] = []
    with mlflow.start_run(run_name=f"compare-{a.target}") as parent:
        mlflow.set_tags({"stage": "model-comparison", "target": a.target})
        mlflow.log_params({
            "target": a.target, "source": a.source, "n_samples": len(X), "n_excluded": len(dropped),
            "features": ",".join(FEATURES), "cv": f"RepeatedStratifiedKFold({a.splits}x{a.repeats})",
            "seed": a.seed,
        })
        mlflow.log_dict({"class_counts": counts, "majority_class_accuracy": round(majority, 4)}, "label_distribution.json")
        mlflow.log_input(
            mlflow.data.from_pandas(pd.concat([X, y.rename("label")], axis=1), name=f"songs-{a.target}", targets="label"),
            context="training",
        )
        if len(dropped):
            mlflow.log_text(dropped.to_csv(index=False), "excluded_unlabeled_songs.csv")

        for name, mtype, hp, model in candidates(a.seed):
            with mlflow.start_run(run_name=name, nested=True) as run:
                is_base = mtype == "dummy"
                mlflow.set_tags({"model_type": mtype, "is_baseline": str(is_base), "target": a.target})
                mlflow.log_param("model_type", mtype)
                mlflow.log_params({k: str(v) for k, v in hp.items()})

                cvr = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=True, n_jobs=1)
                metrics = {}
                for m in scoring:
                    metrics[f"cv_{m}"] = float(cvr[f"test_{m}"].mean())
                    metrics[f"cv_{m}_std"] = float(cvr[f"test_{m}"].std())
                metrics["train_f1_macro"] = float(cvr["train_f1_macro"].mean())  # 與 cv_f1_macro 差距大 = 過擬合
                mlflow.log_metrics(metrics)

                fig, report = plot_confusion(model, X, y, a.seed)
                mlflow.log_figure(fig, "confusion_matrix.png"); plt.close(fig)
                mlflow.log_text(report, "classification_report.txt")

                model.fit(X, y)  # 最終模型:用全部有標籤的資料重訓
                fig = plot_importance(model)
                if fig is not None:
                    mlflow.log_figure(fig, "feature_importance.png"); plt.close(fig)

                # Signature:輸入 = 9 個 double 欄位,輸出 = 字串標籤。部署後輸入不符會被擋下。
                signature = infer_signature(X, model.predict(X))
                mlflow.sklearn.log_model(
                    model, name="model", signature=signature, input_example=X.head(3),
                    # MLflow 3 預設用 skops 安全序列化。隨機森林的樹節點型別需明確列為可信 (這是我們自己訓練的模型)
                    skops_trusted_types=TRUSTED_TYPES,
                )

                results.append({"run": name, "run_id": run.info.run_id, "baseline": is_base, **metrics})
                extra = f"  auc={metrics['cv_roc_auc']:.3f}" if "cv_roc_auc" in metrics else ""
                print(f"  {name:24s} cv_f1_macro={metrics['cv_f1_macro']:.3f}±{metrics['cv_f1_macro_std']:.3f}  "
                      f"cv_acc={metrics['cv_accuracy']:.3f}{extra}  train_f1={metrics['train_f1_macro']:.3f}")

        # ---- 選最佳、註冊、設 alias ------------------------------------------
        base = next(r for r in results if r["baseline"])
        best = max((r for r in results if not r["baseline"]), key=lambda r: r["cv_f1_macro"])
        gain = best["cv_f1_macro"] - base["cv_f1_macro"]
        mlflow.log_metrics({"baseline_cv_f1_macro": base["cv_f1_macro"],
                            "best_cv_f1_macro": best["cv_f1_macro"], "best_f1_gain_over_baseline": gain})
        mlflow.set_tags({"best_run": best["run"], "best_run_id": best["run_id"]})

        print(f"\n最佳模型: {best['run']} (cv_f1_macro={best['cv_f1_macro']:.3f},比基準線高 {gain:+.3f})")
        print(f"註: 若只猜最多的類別,accuracy 就有 {majority:.3f};這裡用 macro-F1 比較,因為它不會被多數類別掩蓋。")
        if not a.no_register:
            mv = mlflow.register_model(f"runs:/{best['run_id']}/model", reg_name)
            client.set_registered_model_alias(reg_name, "champion", mv.version)
            print(f"已註冊 {reg_name} v{mv.version},alias = champion  ->  models:/{reg_name}@champion")

    print(f"\n查看結果: mlflow ui --backend-store-uri {a.tracking_uri}")


if __name__ == "__main__":
    main()
