#!/bin/sh
# Convierte cualquier audio/video a WAV 16 kHz mono PCM, el formato que esperan ambos modelos.
set -eu
in="$1"
out="$2"
mkdir -p "$(dirname "$out")"
ffmpeg -nostdin -hide_banner -loglevel error -y -i "$in" -vn -ac 1 -ar 16000 -c:a pcm_s16le "$out"
dur=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$out")
echo "prep listo: $out (${dur%.*} s)"
