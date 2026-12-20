# 把第 8 章的冠軍模型包成 REST 服務。先執行 python export_model.py 產生 model_export/。
#   docker build -t music-japanese-clf .
#   docker run --rm -p 8080:8080 music-japanese-clf
#   python test_endpoint.py http://127.0.0.1:8080
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# 依賴版本由 MLflow 在訓練時記錄 (已釘死),與訓練環境一致。先裝依賴,可利用 Docker 快取
COPY model_export/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY model_export/ /opt/model/
RUN useradd --create-home app && chown -R app /opt/model
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/ping').status==200 else 1)"

# 容器內已經是乾淨環境,不需要 MLflow 再建 virtualenv -> --env-manager local
CMD ["mlflow", "models", "serve", "-m", "/opt/model", "-h", "0.0.0.0", "-p", "8080", "--env-manager", "local"]
