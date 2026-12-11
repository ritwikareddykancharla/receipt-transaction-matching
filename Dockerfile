# Unbuilt on the author's machine (no Docker available there). See README "Docker".
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY ui ./ui
COPY bench/results/rules_config.json ./bench/results/rules_config.json
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    RTM_UI_DIR=/app/ui \
    RTM_RULES_CONFIG=/app/bench/results/rules_config.json

RUN useradd --system --create-home app
USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"

CMD ["uvicorn", "receipt_match.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
