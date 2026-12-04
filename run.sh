#!/usr/bin/env bash
# Uso:   ./run.sh <archivo dentro de data/input> [args de diarización]
# Ej.:   ./run.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9
# Rehacer pasos: FORCE=all ./run.sh ...   o   FORCE=diar ./run.sh ...  (lista separada por comas)
# Otro modelo ASR sin tocar .env: ASR_MODEL=nvidia/stt_es_fastconformer_hybrid_large_pc ./run.sh ...
#   (si el nombre contiene "whisper", p. ej. Systran/faster-whisper-large-v3, usa el contenedor whisper)
# Los pasos con salida existente se saltan; la unión se rehace siempre (es instantánea).
# La diarización se comparte entre modelos ASR; cada modelo deja su salida en output/<id>/<modelo>/.
set -euo pipefail
# Git Bash (Windows) convierte argumentos como /data/... en C:/Program Files/Git/data/...
# antes de pasarlos a docker; las rutas son del contenedor, así que se desactiva.
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*'
cd "$(dirname "$0")"

if [ $# -lt 1 ]; then
  echo "Uso: $0 <archivo en data/input> [--min-speakers N] [--max-speakers N] [--num-speakers N]" >&2
  exit 1
fi
IN="$1"; shift
[ -f "data/input/$IN" ] || { echo "No existe data/input/$IN" >&2; exit 1; }

ID="${IN%.*}"; ID="${ID//[^A-Za-z0-9._-]/_}"
WORK="/data/work/$ID"
FORCE="${FORCE:-}"
DC=(docker compose run --rm)
ASR_MODEL="${ASR_MODEL:-$( { grep -E '^ASR_MODEL=' .env 2>/dev/null || true; } | tail -1 | cut -d= -f2- | tr -d '\r')}"
ASR_MODEL="${ASR_MODEL:-nvidia/canary-1b-v2}"
TAG="${ASR_MODEL##*/}"; TAG="${TAG%.nemo}"

step() {  # step <nombre> <salida en el host> <comando...>
  local name="$1" out="$2"; shift 2
  if [ -s "$out" ] && [ "$FORCE" != all ] && [[ ",$FORCE," != *",$name,"* ]]; then
    echo "== $name: ya existe $out (usa FORCE=$name para rehacer)"
    return
  fi
  echo "== $name"
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  if [ "$rc" -ne 0 ]; then
    [ "$rc" -eq 137 ] && echo "!! $name: el contenedor se quedó sin memoria (exit 137). Baja ASR_SPLIT_MIN en .env o da más RAM a Docker." >&2
    exit "$rc"
  fi
  echo "   $name: $((SECONDS - t0)) s"
}

mkdir -p data/input data/work data/output models voices

# Una corrida a la vez: si dos personas lanzan run.sh al mismo tiempo, la segunda espera su turno
# en vez de cargar otro modelo en la misma RAM/GPU. mkdir es atómico (sirve en Linux y Git Bash);
# si el dueño del candado ya no existe (corte de luz, kill -9), se retira.
LOCK=data/.lock
until mkdir "$LOCK" 2>/dev/null; do
  holder=$(cat "$LOCK/pid" 2>/dev/null || true)
  if [ -n "$holder" ] && ! kill -0 "$holder" 2>/dev/null; then
    echo "== candado huérfano (pid $holder ya no existe): se retira" >&2
    rm -rf "$LOCK"; continue
  fi
  [ -n "${waiting:-}" ] || { echo "== otra corrida está en curso (pid ${holder:-?}); esperando turno..."; waiting=1; }
  sleep 15
done
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT

step prep "data/work/$ID/audio.wav" \
  "${DC[@]}" merge ./prep.sh "/data/input/$IN" "$WORK/audio.wav"
case "${ASR_MODEL,,}" in  # Whisper va en su propio contenedor (faster-whisper); el resto, NeMo
  *whisper*) ASR_CMD=("${DC[@]}" whisper python whisper_asr.py) ;;
  *)         ASR_CMD=("${DC[@]}" asr python asr.py) ;;
esac
step asr "data/work/$ID/asr_$TAG.json" \
  "${ASR_CMD[@]}" --model "$ASR_MODEL" --audio "$WORK/audio.wav" --out "$WORK/asr_$TAG.json"
step diar "data/work/$ID/diar.json" \
  "${DC[@]}" diar python diarize.py --audio "$WORK/audio.wav" --out "$WORK/diar.json" "$@"
OUT="/data/output/$ID/$TAG"
FORCE=all step merge "data/output/$ID/$TAG/transcript.json" \
  "${DC[@]}" merge python merge.py --asr "$WORK/asr_$TAG.json" --diar "$WORK/diar.json" --out-dir "$OUT"

# Los contenedores escriben como root: devolver la propiedad al usuario del host
# (en Windows no aplica: Docker Desktop no traslada uid/gid a NTFS)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) ;;
  *) "${DC[@]}" merge chown -R "$(id -u):$(id -g)" "$WORK" "/data/output/$ID" >/dev/null ;;
esac

echo "Listo: data/output/$ID/$TAG/transcript.txt"
echo "Visor: abre visor.html en el navegador y elige la carpeta data"
