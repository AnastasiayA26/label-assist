FROM python:3.11-slim-bookworm AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    LABEL_DB=/data/annotations.sqlite3 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=25 \
    PATH="/app/.venv/bin:$PATH" UV_PYTHON_DOWNLOADS=never
WORKDIR /app
RUN pip install --no-cache-dir uv==0.11.31
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
FROM dependencies AS app
COPY . .
RUN uv sync --locked --no-dev --no-editable --no-cache \
 && useradd --create-home --uid 10001 annotator \
 && mkdir -p /data && chown annotator:annotator /data \
 && chmod +x /app/scripts/entrypoint.sh
USER annotator
EXPOSE 8501
VOLUME ["/data"]
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s \
 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
ENTRYPOINT ["/app/scripts/entrypoint.sh"]
CMD ["streamlit", "run", "ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
