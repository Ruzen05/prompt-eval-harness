FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROMPT_EVAL_HOST=0.0.0.0 \
    PROMPT_EVAL_PORT=8000 \
    PROMPT_EVAL_DB_PATH=/data/prompt_eval.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY samples ./samples

RUN pip install --no-cache-dir . && mkdir -p /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["prompt-eval", "serve", "--host", "0.0.0.0", "--port", "8000"]
