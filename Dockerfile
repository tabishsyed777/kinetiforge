FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libegl1 \
    libgles2 \
    libglew2.2 \
    libglfw3 \
    libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml README.md* ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY configs/ ./configs/

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "tests"]
