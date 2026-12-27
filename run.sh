#!/usr/bin/env bash
# Uso:   ./run.sh <archivo dentro de data/input> [args de diarización]
# Ej.:   ./run.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9
# Rehacer pasos: FORCE=all ./run.sh ...   o   FORCE=diar ./run.sh ...  (lista separada por comas)
# Otro modelo ASR sin tocar .env: ASR_MODEL=nvidia/stt_es_fastconformer_hybrid_large_pc ./run.sh ...
#   (si el nombre contiene "whisper", p. ej. Systran/faster-whisper-large-v3, usa el contenedor whisper)
# Otro diarizador: DIAR_BACKEND=diarizen ./run.sh ...  (pyannote por defecto | diarizen | nemotron)
# Los pasos con salida existente se saltan; la unión se rehace siempre (es instantánea).
# La diarización se comparte entre modelos ASR; cada modelo deja su salida en output/<id>/<modelo>/
# (con otro diarizador: output/<id>/<modelo>__<diarizador>/, y su diarización en work/<id>/diar_<diarizador>.json).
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
DCA=(docker compose --profile alternativos run --rm)   # servicios diarizen y nemotron
envval() {  # variable de entorno o, si no está, su valor en .env
  local v; v=$( { grep -E "^$1=" .env 2>/dev/null || true; } | tail -1 | cut -d= -f2- | tr -d '\r')
  echo "${!1:-$v}"
}
ASR_MODEL="$(envval ASR_MODEL)"; ASR_MODEL="${ASR_MODEL:-nvidia/canary-1b-v2}"
TAG="${ASR_MODEL##*/}"; TAG="${TAG%.nemo}"
DIAR_BACKEND="$(envval DIAR_BACKEND)"; DIAR_BACKEND="${DIAR_BACKEND:-pyannote}"
case "$DIAR_BACKEND" in
  pyannote) DIAR_JSON=diar.json;          SUFFIX="";           DIAR_CMD=("${DC[@]}" diar python diarize.py) ;;
  diarizen) DIAR_JSON=diar_diarizen.json; SUFFIX="__diarizen"; DIAR_CMD=("${DCA[@]}" diarizen python diarize_diarizen.py) ;;
  nemotron) DIAR_JSON=diar_nemotron.json; SUFFIX="__nemotron"; DIAR_CMD=("${DCA[@]}" nemotron python diarize_nemotron.py) ;;
  *) echo "DIAR_BACKEND desconocido: $DIAR_BACKEND (usa pyannote, diarizen o nemotron)" >&2; exit 1 ;;
esac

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

# Una corrida a la vez: si dos personas lanzan run.sh, o el worker (worker/) está procesando una
# audiencia, la segunda espera su turno en vez de cargar otro modelo en la misma RAM/GPU.
# En Linux, flock: el sistema suelta el candado si el proceso muere (corte de luz, kill -9), sin
# depender de un número de proceso que tras reiniciar puede tener otro programa. El worker toma el
# mismo archivo. En Git Bash no hay flock: se usa mkdir (atómico) con el pid.
if command -v flock >/dev/null 2>&1; then
  exec 9>data/.pipeline.lock
  if ! flock -n 9; then
    echo "== otra corrida o el worker usa el pipeline; esperando turno..."
    flock 9
  fi
else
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
fi

# El LLM del worker puede haber quedado cargado entre dos análisis: se baja para liberar la GPU
docker compose --profile llm stop llm >/dev/null 2>&1 || true

step prep "data/work/$ID/audio.wav" \
  "${DC[@]}" merge ./prep.sh "/data/input/$IN" "$WORK/audio.wav"
case "${ASR_MODEL,,}" in  # Whisper va en su propio contenedor (faster-whisper); el resto, NeMo
  *whisper*) ASR_CMD=("${DC[@]}" whisper python whisper_asr.py) ;;
  *)         ASR_CMD=("${DC[@]}" asr python asr.py) ;;
esac
step asr "data/work/$ID/asr_$TAG.json" \
  "${ASR_CMD[@]}" --model "$ASR_MODEL" --audio "$WORK/audio.wav" --out "$WORK/asr_$TAG.json"
step diar "data/work/$ID/$DIAR_JSON" \
  "${DIAR_CMD[@]}" --audio "$WORK/audio.wav" --out "$WORK/$DIAR_JSON" "$@"
RUN_DIR="$ID/$TAG$SUFFIX"
FORCE=all step merge "data/output/$RUN_DIR/transcript.json" \
  "${DC[@]}" merge python merge.py --asr "$WORK/asr_$TAG.json" --diar "$WORK/$DIAR_JSON" --out-dir "/data/output/$RUN_DIR"

# Los contenedores escriben como root: devolver la propiedad al usuario del host
# (en Windows no aplica: Docker Desktop no traslada uid/gid a NTFS)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) ;;
  *) "${DC[@]}" merge chown -R "$(id -u):$(id -g)" "$WORK" "/data/output/$ID" >/dev/null ;;
esac

echo "Listo: data/output/$RUN_DIR/transcript.txt"
echo "Visor: abre visor.html en el navegador y elige la carpeta data"
