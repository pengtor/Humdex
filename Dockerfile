# CPU image for Humdex search and evaluation.
# Base image: Python 3.12 to match .python-version from the project.
FROM python:3.12-slim
# Copy the official uv binary into the image (no pip bootstrap needed).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
# Unbuffered output, compile .pyc for faster startup, copy (not hardlink) into
# layers, and put the Hugging Face cache in the mounted volume path.
ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface
# All project paths are relative (data/..., eval/...), so work from the repo root.
WORKDIR /app
# Copy the lockfile and manifest first so dependency install is cached in a layer.
# README.md is needed by the build backend for project metadata.
COPY pyproject.toml uv.lock .python-version README.md ./
# Install locked runtime dependencies into /app/.venv (project not yet copied).
RUN uv sync --frozen --no-dev --no-install-project
# Copy only code and metadata needed at runtime; .dockerignore excludes data/,
# .venv/, caches and VCS files.
COPY src ./src
COPY scripts ./scripts
COPY eval ./eval
# Install the project package itself using the same frozen lockfile.
RUN uv sync --frozen --no-dev
# Put the venv on PATH so plain `python` uses the locked environment.
ENV PATH="/app/.venv/bin:$PATH"
# Default command; just docker-search / docker-eval override it.
CMD ["python", "scripts/search.py", "--help"]
