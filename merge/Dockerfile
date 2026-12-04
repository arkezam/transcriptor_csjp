FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY prep.sh merge.py test_merge.py evaluar.py test_evaluar.py ./
RUN chmod +x prep.sh && python -m unittest -q test_merge test_evaluar
