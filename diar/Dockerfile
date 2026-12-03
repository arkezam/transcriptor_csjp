FROM python:3.12-slim

# Imagen separada de la de ASR: NeMo 3.0 exige lightning<=2.4.0 y pyannote 4.x
# lightning>=2.4; juntos solo conviven fijando 2.4.0.
# TORCH_INDEX_URL: ver comentario en asr/Dockerfile (CPU por defecto).
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG PYANNOTE_VERSION=4.0.7

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    MPLCONFIGDIR=/tmp/mpl

# ffmpeg: lo usa torchcodec (decodificación de pyannote) y enroll.py
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" torchaudio torchcodec \
 && echo "torch==${TORCH_VERSION}" > /constraints.txt \
 && pip install -c /constraints.txt "pyannote.audio==${PYANNOTE_VERSION}" soundfile

WORKDIR /app
COPY voices.py diarize.py enroll.py ./
