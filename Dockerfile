# DGX Lab app image: API + built UI. No GPU needed: benchmark Ollama models and OpenAI-compatible
# endpoints from here. For local vLLM serving on an NVIDIA GPU, run ./startup.sh on the host instead.
#
#   docker compose up              # app on http://127.0.0.1:8080
#   docker compose --profile ollama up

FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
# The wheel bundles a starter experiment, KPI targets and golden set from these folders.
COPY configs ./configs
COPY evals ./evals
RUN uv sync --frozen --no-dev
COPY scripts ./scripts
COPY --from=web /web/dist ./web/dist
ENV PATH=/app/.venv/bin:$PATH \
    DGX_LAB_ROOT=/data \
    DGX_LAB_CONTAINER=1
VOLUME /data
EXPOSE 8080
CMD ["dgxlab-server", "--host", "0.0.0.0", "--port", "8080"]
