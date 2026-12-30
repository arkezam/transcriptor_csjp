FROM python:3.12-slim

# faster-whisper (CTranslate2): Whisper cuantizado en int8, mucho más rápido en CPU que la
# versión de PyTorch. Va aparte de asr/ porque sus dependencias no se mezclan con NeMo.
# GPU: CTranslate2 necesita cuBLAS 12 y cuDNN 9. docker-compose.gpu.yml pasa WHISPER_GPU=1 y
# se instalan como paquetes pip (unos 1,5 GB); en CPU no se instalan.
ARG FASTER_WHISPER_VERSION=1.2.1
ARG WHISPER_GPU=0
ARG WHISPER_CUDA_LIBS="nvidia-cublas-cu12 nvidia-cudnn-cu12==9.*"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.12/site-packages/nvidia/cudnn/lib

RUN pip install "faster-whisper==${FASTER_WHISPER_VERSION}" soundfile \
 && if [ "$WHISPER_GPU" = 1 ]; then pip install ${WHISPER_CUDA_LIBS}; fi

WORKDIR /app
COPY whisper_asr.py hotwords.py test_hotwords.py ./
RUN python -m unittest -q test_hotwords
