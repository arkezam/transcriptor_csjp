"""Diarización con NVIDIA Nemotron-3-Diarization -> mismo JSON que diarize.py.

Usa la implementación de Hugging Face Transformers (>= 5.26), que ya viene en la imagen de asr:
NeMo 3.0.0 no carga este modelo (su codificador usa RoPE, que llegó a NeMo después de 3.0.0).
docker-compose monta ./diar en /diar, así que no hace falta otra imagen.
Licencia OpenMDW 1.1 (uso comercial permitido).
Límites: hasta 8 hablantes (el modelo tiene 8 salidas) y no recibe el número de hablantes.
Audio largo: el modo "offline" recorre la grabación en bloques de 340 tramas (27,2 s) más 40 de
contexto, con una memoria de hablantes entre bloques; la memoria no crece con la duración.
Sin identificación de voces registradas: devuelve SPEAKER_XX (ver turns.build_result).
"""
import argparse
import os
import sys
import time

import soundfile as sf
import torch

from turns import build_result, parse_segment, write_result

DEFAULT_MODEL = "nvidia/Nemotron-3-Diarization"
MAX_SPEAKERS = 8
# Parámetros del modo offline que se guardan en diar.json (vienen en la configuración del modelo)
OFFLINE_PARAMS = ("chunk_length", "chunk_right_context", "chunk_left_context", "fifo_length",
                  "speaker_cache_update_period")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--model", default=os.getenv("NEMOTRON_MODEL", DEFAULT_MODEL))
    ap.add_argument("--num-speakers", type=int)
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    args = ap.parse_args()

    asked = args.num_speakers or args.max_speakers or args.min_speakers
    if asked:
        print(f"Nemotron no recibe el número de hablantes: se ignora "
              f"(--num/--min/--max-speakers). Detecta hasta {MAX_SPEAKERS}.", file=sys.stderr)
    if (args.num_speakers or args.min_speakers or 0) > MAX_SPEAKERS:
        print(f"AVISO: se esperan más de {MAX_SPEAKERS} hablantes; Nemotron mezclará algunos.",
              file=sys.stderr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = int(os.getenv("CPU_THREADS", "0") or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        print(f"Ejecutando en CPU con {torch.get_num_threads()} hilos.", file=sys.stderr)

    from transformers import AutoModelForAudioFrameClassification, AutoProcessor

    t0 = time.time()
    # Descarga a HF_HOME (/models/hf); con HF_HUB_OFFLINE=1 usa solo lo ya descargado.
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForAudioFrameClassification.from_pretrained(args.model).to(device).eval()
    t_load = time.time() - t0

    audio, sr = sf.read(args.audio, dtype="float32")
    if audio.ndim != 1 or sr != processor.feature_extractor.sampling_rate:
        sys.exit(f"{args.audio}: se esperaba audio mono de {processor.feature_extractor.sampling_rate} Hz. "
                 f"Ejecuta prep primero.")
    t1 = time.time()
    inputs = processor(audio, sampling_rate=sr).to(device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits  # (1, tramas de 10 ms, 8 hablantes)
    segments = processor.extract_speaker_dict(logits, inputs.get("attention_mask"))[0]
    t_diar = time.time() - t1

    raw = [parse_segment((s["Start"], s["End"], s["Speaker"])) for s in segments]
    offline = {k: getattr(model.config, k) for k in OFFLINE_PARAMS if hasattr(model.config, k)}
    result = build_result(
        raw, pipeline=args.model, audio=args.audio, duration_s=len(audio) / sr,
        device=str(device), params={"offline": offline, "max_speakers": MAX_SPEAKERS},
        load_s=t_load, diarize_s=t_diar,
        gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
