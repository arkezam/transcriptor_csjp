FROM python:3.12-slim

# faster-whisper (CTranslate2): Whisper cuantizado en int8, mucho más rápido en CPU que la
# versión de PyTorch. Va aparte de asr/ porque sus dependencias no se mezclan con NeMo.
# GPU: no configurado (CTranslate2 necesitaría cuBLAS/cuDNN 9 en la imagen).
ARG FASTER_WHISPER_VERSION=1.2.1

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf

RUN pip install "faster-whisper==${FASTER_WHISPER_VERSION}" soundfile

WORKDIR /app
COPY whisper_asr.py .
