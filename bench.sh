#!/usr/bin/env bash
# Mide los modelos ASR sobre una audiencia: tiempo de cada paso, RTF y RAM pico.
# Uso:   ./bench.sh <archivo en data/input> [args de diarización]
# Ej.:   ./bench.sh audiencia_0457.mp3 --min-speakers 3 --max-speakers 9
# Elegir modelos: MODELOS="nvidia/canary-1b-v2 nvidia/parakeet-tdt-0.6b-v3" ./bench.sh ...
# Siempre rehace el ASR de cada modelo (para medirlo). Prep y diarización se hacen una sola vez y
# se reutilizan; sus tiempos salen de diar.json. Para medir la diarización de nuevo:
# FORCE=diar ./run.sh <archivo> ...  antes de este script.
# Resultado: tabla en pantalla y una fila por modelo en data/output/tiempos.csv (Excel, separador ;).
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 1 ]; then
  echo "Uso: $0 <archivo en data/input> [--min-speakers N] [--max-speakers N] [--num-speakers N]" >&2
  exit 1
fi
IN="$1"; shift
[ -f "data/input/$IN" ] || { echo "No existe data/input/$IN" >&2; exit 1; }
ID="${IN%.*}"; ID="${ID//[^A-Za-z0-9._-]/_}"
MODELOS="${MODELOS:-nvidia/stt_es_fastconformer_hybrid_large_pc nvidia/parakeet-tdt-0.6b-v3 nvidia/canary-1b-v2 Systran/faster-whisper-large-v3}"
CSV=data/output/tiempos.csv
LOGS="data/output/$ID/logs"
mkdir -p "$LOGS"

envval() {  # variable de entorno o, si no está, su valor en .env
  local v; v=$( { grep -E "^$1=" .env 2>/dev/null || true; } | tail -1 | cut -d= -f2- | tr -d '\r')
  echo "${!1:-$v}"
}
SPLIT="$(envval ASR_SPLIT_MIN)"
case "$(envval DIAR_BACKEND)" in  # el diarizador elegido deja su resultado en otro archivo (ver run.sh)
  diarizen) DIAR_JSON=diar_diarizen.json ;;
  nemotron) DIAR_JSON=diar_nemotron.json ;;
  *)        DIAR_JSON=diar.json ;;
esac

mem_watch() {  # cada ~2 s: "asr 2.54" / "diar 3.10" (GiB) de los contenedores de este proyecto
  while :; do
    docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2>/dev/null | awk '
      $1 ~ /-(asr|whisper|diar|diarizen|nemotron)-run-/ {
        v = $2; n = v + 0
        if (v ~ /MiB/) n /= 1024; else if (v ~ /KiB/) n /= 1048576; else if (v !~ /GiB/) n /= 1073741824
        printf "%s %.2f\n", ($1 ~ /-(diar|diarizen|nemotron)-run-/ ? "diar" : "asr"), n; fflush() }'
    sleep 2
  done
}
peak() {  # peak <asr|diar> <archivos .mem...>
  local k="$1"; shift
  awk -v k="$k" '$1 == k && $2 > m { m = $2 } END { if (m) printf "%.1f", m; else printf "-" }' "$@" 2>/dev/null || echo -
}
jget() { [ -f "$2" ] || return 0; sed -n "s/^ \"$1\": \(.*\),\$/\1/p" "$2" | head -1; }  # clave de primer nivel
step_s() { sed -n "s/^   $1: \([0-9]*\) s\$/\1/p" "$2" | tail -1; }  # "   asr: 240 s" de run.sh
dec() { local v="${1:--}"; echo "${v//./,}"; }                       # decimal con coma para Excel

[ -s "$CSV" ] || echo "fecha;audio;minutos;modelo;partes_min;hilos;carga_s;transcribe_s;rtf;asr_total_s;ram_asr_gb;palabras;diar_s;rtf_diar;ram_diar_gb;merge_s;estado" > "$CSV"

declare -a TABLA=()
for M in $MODELOS; do
  TAG="${M##*/}"; TAG="${TAG%.nemo}"
  log="$LOGS/$TAG.log"; mem="$LOGS/$TAG.mem"; : > "$mem"
  echo; echo "################ $M"
  mem_watch >> "$mem" & wp=$!
  rc=0
  ASR_MODEL="$M" FORCE=asr ./run.sh "$IN" "$@" 2>&1 | tee "$log" || rc=$?
  kill "$wp" 2>/dev/null || true; wait "$wp" 2>/dev/null || true

  A="data/work/$ID/asr_$TAG.json"; D="data/work/$ID/$DIAR_JSON"
  if [ "$rc" -ne 0 ]; then
    estado="error $rc"; carga=-; trans=-; rtf=-; pal=-
    [ "$rc" -eq 137 ] && estado="sin memoria (137)"
  else
    estado=ok
    carga=$(jget load_s "$A"); trans=$(jget transcribe_s "$A"); rtf=$(jget rtf "$A")
    pal=$(grep -c '"word":' "$A" || true)
  fi
  dur=$(jget duration_s "$D"); dur=${dur:-$(jget duration_s "$A")}
  min=$(awk -v d="${dur:-0}" 'BEGIN { printf "%.1f", d / 60 }')
  hilos=$(jget threads "$A"); dd=$(jget diarize_s "$D")
  rtfd=$(awk -v t="${dd:-0}" -v d="${dur:-0}" 'BEGIN { if (d > 0 && t > 0) printf "%.3f", t / d; else printf "-" }')
  asr_s=$(step_s asr "$log"); merge_s=$(step_s merge "$log")
  ram_a=$(peak asr "$mem"); ram_d=$(peak diar "$mem")
  [ "$ram_d" = - ] && ram_d=$(peak diar "$LOGS"/*.mem)

  echo "$(date '+%Y-%m-%d %H:%M');$IN;$(dec "$min");$TAG;${SPLIT:--};${hilos:--};$(dec "$carga");$(dec "$trans");$(dec "$rtf");${asr_s:--};$(dec "$ram_a");${pal:--};$(dec "${dd:--}");$(dec "$rtfd");$(dec "$ram_d");${merge_s:--};$estado" >> "$CSV"
  TABLA+=("$(printf '%-38s %8s %7s %10s %7s %9s %8s  %s' "$TAG" "${ram_a} GB" "${carga}s" "${trans}s" "$rtf" "${asr_s:--}s" "$pal" "$estado")")
done

echo
echo "================ $IN  (${min} min de audio, partes de ${SPLIT:-?} min, ${hilos:-?} hilos)"
printf '%-38s %8s %7s %10s %7s %9s %8s  %s\n' modelo "RAM pico" carga transcribe RTF "ASR total" palabras estado
printf '%s\n' "${TABLA[@]}"
echo "Diarización (una vez, compartida): ${dd:-?} s, RTF ${rtfd}, RAM pico ${ram_d} GB (\"-\" si se reutilizó de antes)"
echo "Tiempo de una corrida completa = ASR total + diarización + unión (~2 s)."
echo "Filas guardadas en $CSV; registros en $LOGS/  (medición completa: $((SECONDS / 60)) min)"
