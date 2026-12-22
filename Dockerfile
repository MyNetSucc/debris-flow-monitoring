FROM python:3.11.18-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py camera_status_demo.json cctv_demo.json ./
COPY web_gis ./web_gis
COPY saved_images/demo ./saved_images/demo

RUN mkdir -p /app/saved_images /app/logs/metrics /app/state \
    && useradd --uid 10001 --no-create-home appuser \
    && chown -R appuser:appuser /app/saved_images /app/logs /app/state

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", 8000)}/healthz', timeout=3)" || exit 1

CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8000}"]
