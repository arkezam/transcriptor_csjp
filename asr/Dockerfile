FROM python:3.12-slim

# TORCH_INDEX_URL elige la build de PyTorch (se pasa desde .env):
#   CPU:  https://download.pytorch.org/whl/cpu   (por defecto, imagen más liviana)
#   GPU:  https://pypi.org/simple                (CUDA 13, driver NVIDIA >= 580)
#   GPU con driver antiguo o V100: https://download.pytorch.org/whl/cu126
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG NEMO_VERSION=3.0.0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    NEMO_CACHE_DIR=/models/nemo

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# torch primero y fijado por constraint, para que NeMo no lo reemplace por otra build de CUDA
RUN pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
 && echo "torch==${TORCH_VERSION}" > /constraints.txt \
 && pip install -c /constraints.txt "nemo_toolkit[asr]==${NEMO_VERSION}"

WORKDIR /app
COPY asr.py .
