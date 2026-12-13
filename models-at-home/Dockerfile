# syntax=docker/dockerfile:1

ARG LLAMA_CPP_BACKEND=vulkan

############################
# 1) Builder stage
############################
# Современный стек 2026:
# - Python 3.12
# - CUDA 12.4.1 (Docker образ)
# - PyTorch 2.9.1 + matching torchvision/torchaudio
# - Torch SDPA (no implicit FlashAttention binary)
# - Liger Kernel 0.8.4 (Transformers 4 profile) (Python/Triton)
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS builder
ARG LLAMA_CPP_BACKEND

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ca-certificates \
    curl \
    software-properties-common \
    cmake \
    build-essential \
    ninja-build \
    libgl1 \
    libgomp1 \
    libvulkan-dev \
 && add-apt-repository ppa:deadsnakes/ppa -y \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
 && rm -rf /var/lib/apt/lists/*

# Устанавливаем uv (быстрый pip, 10-100x быстрее)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# venv для зависимостей через uv
ENV VENV_PATH=/opt/venv
RUN uv venv ${VENV_PATH} --python python3.12
ENV PATH="${VENV_PATH}/bin:${PATH}"
ENV VIRTUAL_ENV="${VENV_PATH}"

WORKDIR /app

# Сначала зависимости (для кеширования слоёв)
# Full Studio requirements are installed by the backend stage in this same venv.

# ============================================================
# УСТАНОВКА ЗАВИСИМОСТЕЙ ЧЕРЕЗ UV с кэшированием между сборками
# --mount=type=cache сохраняет скачанные пакеты на хосте
# ============================================================

# 1. Pin the complete Torch pair; later dependency resolution cannot replace it.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
    torch==2.9.1 \
    torchvision==0.24.1 \
    torchaudio==2.9.1

# 2. Use Torch SDPA. Do not install an old FlashAttention binary into a new
# Torch ABI. The current FlashAttention release has no matching official
# Torch 2.9 / CPython 3.12 wheel; a source build needs separate validation.

# Preserve the selected CUDA ABI through all later resolver operations.
RUN python -c "from importlib.metadata import version; from pathlib import Path; Path('/app/torch-constraints.txt').write_text('\n'.join(n+'=='+version(n) for n in ('torch','torchvision','torchaudio'))+'\n')"

# Minimal package dependencies here; the backend stage installs the canonical
# unified profile into this exact /opt/venv, never a second environment.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --constraint /app/torch-constraints.txt \
      transformers==5.17.0 accelerate==1.16.0 tqdm safetensors

# Теперь код (ВАЖНО: .dockerignore должен исключать datasets/out/.runs и т.п.)
COPY . /app

# Нормализуем sh-скрипты, но не падаем, если папки нет
RUN if [ -d scripts ]; then \
      find scripts -type f -name "*.sh" -exec sed -i 's/\r$//' {} \; -exec chmod +x {} \;; \
    fi

# Установим проект через uv
RUN uv pip install --constraint /app/torch-constraints.txt -e . \
 && uv pip check

############################
# 2) Runtime stage
############################
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04 AS runtime
ARG LLAMA_CPP_BACKEND

LABEL com.modelsathome.image="models-at-home-studio"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
 && add-apt-repository ppa:deadsnakes/ppa -y \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-dev \
    libgl1 \
    libegl1 \
    libxext6 \
    libx11-6 \
    libxcb1 \
    libgomp1 \
    libvulkan1 \
    vulkan-tools \
    # Для JIT компиляции DeepSpeed ops (cpu_adam и др.)
    build-essential \
    ninja-build \
    libaio-dev \
 && rm -rf /var/lib/apt/lists/*

# Гарантируем запись в /etc/passwd для uid/gid=1000 (нужно для getpass.getuser()).
# Это важно при запуске контейнера с user: "1000:1000" в docker-compose.
RUN getent group 1000 >/dev/null || groupadd -g 1000 appgroup \
 && id -u 1000 >/dev/null 2>&1 || useradd -m -u 1000 -g 1000 -s /bin/bash appuser

# Подхватываем venv из builder
ENV VENV_PATH=/opt/venv
COPY --from=builder ${VENV_PATH} ${VENV_PATH}
ENV PATH="${VENV_PATH}/bin:${PATH}"

WORKDIR /app
COPY --from=builder /app /app

# Директории под монтирования (не обязательно, но удобно)
RUN mkdir -p /app/datasets /app/out /app/.runs
RUN mkdir -p /root/.triton/autotune

ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8
ENV LLAMA_CPP_BACKEND=${LLAMA_CPP_BACKEND}
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV MKL_THREADING_LAYER=GNU
ENV PYTHONUNBUFFERED=1

EXPOSE 8501
CMD ["./scripts/run_studio.sh"]
