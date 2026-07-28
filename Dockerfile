FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HEIMDALL_SHOWCASE_PORT=8000 \
    HEIMDALL_SHOWCASE_MODELS_DIR=/models \
    HOME=/models \
    TORCH_HOME=/models/torch \
    YOLO_CONFIG_DIR=/models/ultralytics \
    XDG_CACHE_HOME=/models/.cache

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg iputils-ping libcap2-bin \
    && setcap cap_net_raw+ep /usr/bin/ping \
    && getcap /usr/bin/ping | grep -q 'cap_net_raw' \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu ".[ml,showcase]"

COPY scripts ./scripts

CMD ["heimdall-showcase"]
