# Lean runtime image: engine + CLI + API, no training dependencies (pip install . from pyproject.toml).
#
#   docker build -t textrecognizer .
#   docker run --rm -v "$PWD/samples:/data" textrecognizer /data/115_1.png      # CLI
#   docker run --rm -p 8000:8000 --entrypoint uvicorn textrecognizer \
#       textrecognizer.api:app --host 0.0.0.0 --port 8000 --workers 1                     # API
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# pip builds in-tree: build/ would keep a second copy of the models in the image
RUN pip install --no-cache-dir . && rm -rf src build
EXPOSE 8000
ENTRYPOINT ["textrecognizer"]
