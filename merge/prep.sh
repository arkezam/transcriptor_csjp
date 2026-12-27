#!/bin/sh
# Convierte cualquier audio/video a WAV 16 kHz mono PCM, el formato que esperan ambos modelos.
# Escribe en un temporal y lo renombra al final: un corte a mitad deja solo el .part.wav,
# que la siguiente corrida ignora y rehace, en vez de un WAV incompleto que pasaría por bueno.
set -eu
in="$1"
out="$2"
tmp="$out.part.wav"
mkdir -p "$(dirname "$out")"
ffmpeg -nostdin -hide_banner -loglevel error -y -i "$in" -vn -ac 1 -ar 16000 -c:a pcm_s16le "$tmp"
mv -f "$tmp" "$out"
dur=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$out")
echo "prep listo: $out (${dur%.*} s)"
