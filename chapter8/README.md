# Chapter 8 — MLflow Tracking + Signature 音樂分類模型,Docker 部署

## 任務

用 9 個 Spotify 音訊特徵 (舞動性、能量、情緒、原聲度、器樂度、現場感、語音度、節奏、響度)
預測一首歌是 **日系 (japanese) 還是非日系 (non_japanese)**。
標籤來自曲風標籤:含「日本 / 日系 / 動漫 / vocaloid」者為日系。94 首中有 16 首沒有曲風標籤,
這些歌不會被猜測,直接排除,剩 78 首 (日系 51、非日系 27)。

`--target genre_group` (日/華/韓/其他四分類) 與 `--target mode` (大小調) 也能跑,
但在這份資料上幾乎學不到東西 (見下方「結果怎麼看」),所以預設不用。

## 步驟 (都在 chapter8 資料夾內執行)

```bash
pip install -r requirements-ml.txt

python train.py                              # 訓練 6 個候選模型,記錄到 MLflow,註冊冠軍
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000 看實驗結果

python export_model.py                       # 冠軍模型 -> model_export/
docker build -t music-japanese-clf .
docker run --rm -p 8080:8080 music-japanese-clf
python test_endpoint.py                      # 另開終端機測試
```

沒有 Docker 也可以先在本機測試同一個服務:
`mlflow models serve -m model_export --env-manager local -p 5001`,再 `python test_endpoint.py http://127.0.0.1:5001`。

改讀第 7 章的資料庫:`export DATABASE_URL=...` 後 `python train.py --source postgres`。

## MLflow 記錄了什麼

| 項目 | 內容 |
|---|---|
| 父 run `compare-japanese` | 資料來源、樣本數、類別分布、交叉驗證設定、被排除的歌 (csv)、資料集 (`log_input`)、基準線與最佳模型的分數差 |
| 子 run × 6 | 基準線 (永遠猜最多的類別)、Logistic Regression × 3 (C=0.1/1/10)、Random Forest × 2 (depth=3/不限) |
| Parameters | 模型類型與超參數 |
| Metrics | `cv_f1_macro` / `cv_accuracy` / `cv_roc_auc` 與標準差 (5 折 × 重複 3 次)、`train_f1_macro` |
| Artifacts | 混淆矩陣、分類報告、特徵重要度、模型 (含 signature 與 input_example) |
| Model Registry | `music-japanese-classifier`,最佳模型設 alias `champion` |

## Signature 是什麼、有什麼用

訓練時 `infer_signature(X, model.predict(X))` 記錄模型的輸入輸出格式,存在模型的 `MLmodel` 檔:

- 輸入:9 個必填的 `double` 欄位 (名稱固定)
- 輸出:字串 (`japanese` / `non_japanese`)

部署後服務會依 signature 檢查每個請求,不符直接回 400,不會讓錯誤資料進到模型。
`test_endpoint.py` 會示範缺欄位、型別錯誤兩種被擋下的情況。

標準化 (`StandardScaler`) 包在 sklearn Pipeline 裡一起存,所以服務吃的是「原始特徵」,不用在呼叫端另外處理。

## 結果怎麼看 (重要)

資料只有 78 首,結果請保守解讀:

* 猜「永遠是日系」準確率就有 65%,所以用 **macro-F1** 比較。基準線 0.395,最佳模型約 0.66,有進步但標準差約 0.08。
* Random Forest 兩種深度的分數差距遠小於標準差,等於打平。深度不限的 `train_f1` 是 1.0
  (完全背下訓練資料),`depth=3` 的過擬合較輕,實務上通常選簡單的。`train.py` 目前單純取最高分。
* 線性模型 (Logistic Regression) 幾乎沒學到東西 (AUC 約 0.56),表示特徵與標籤的關係不是線性的。
* 音訊特徵描述的是「聽起來怎樣」,不是「哪國的歌」,所以四分類與大小調分類都很弱。

## 關於 skops 信任型別

MLflow 3 預設用 skops 儲存 sklearn 模型。Random Forest 含有 `sklearn.tree._tree.Tree` 型別,
載入時需明確列為可信,`train.py` 只放行這一個型別 (`skops_trusted_types`)。這個資訊會記在模型的 `MLmodel`,
Docker 與第 9 章載入時不用再設定。**只載入你自己訓練、或完全信任來源的模型檔。**

## 檔案

| 檔案 | 用途 |
|---|---|
| labels.py | 資料載入 (CSV / PostgreSQL)、標籤規則 |
| train.py | 訓練、MLflow 記錄、註冊 |
| export_model.py | 從 Model Registry 匯出冠軍模型到 model_export/ |
| test_endpoint.py | 測試模型服務 (含 signature 驗證失敗的情況) |
| Dockerfile / .dockerignore | 模型服務映像檔 |
| model_export/ | 已預先訓練好的冠軍模型 (重新執行 export_model.py 會覆蓋) |
