"""Diarización con NVIDIA Nemotron-3-Diarization (Sortformer, NeMo 3.0) -> mismo JSON que diarize.py.

Corre en la imagen de asr (NeMo 3.0); docker-compose monta ./diar en /diar, así que no hace falta
otra imagen. Licencia OpenMDW 1.1 (uso comercial permitido).
Límites: hasta 8 hablantes (el modelo tiene 8 salidas) y no recibe el número de hablantes.
Audio largo: modo por bloques con la configuración "offline" de la ficha del modelo (30,4 s).
Sin identificación de voces registradas: devuelve SPEAKER_XX (ver turns.build_result).
"""
import argparse
import os
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

from turns import build_result, parse_segment, write_result

DEFAULT_MODEL = "nvidia/Nemotron-3-Diarization"
MAX_SPEAKERS = 8
# Ficha del modelo, configuración de latencia muy alta (30,4 s), en bloques de 80 ms
STREAMING = {"spkcache_len": 264, "fifo_len": 40, "chunk_len": 340,
             "chunk_right_context": 40, "spkcache_update_period": 300}



def classic_cuda_allocator() -> None:
    """Asignador clásico de PyTorch aunque la variable de entorno no llegue o cambie de nombre:
    expandable_segments falla en WSL2 ("CUDA driver error: device not ready"). Ver asr/asr.py."""
    conf = (os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF") or "").lower()
    if "expandable_segments:true" not in conf:
        try:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        except Exception as e:  # API interna: si no existe, queda la variable de entorno
            print(f"(no se pudo fijar el asignador: {e})", file=sys.stderr)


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
    else:
        classic_cuda_allocator()

    from nemo.collections.asr.models import SortformerEncLabelModel

    t0 = time.time()
    if Path(args.model).suffix == ".nemo":
        model = SortformerEncLabelModel.restore_from(args.model, map_location=device, strict=False)
    else:
        model = SortformerEncLabelModel.from_pretrained(args.model, map_location=device)
    model.eval()
    for key, value in STREAMING.items():
        setattr(model.sortformer_modules, key, value)
    model._check_streaming_parameters()
    t_load = time.time() - t0

    t1 = time.time()
    with torch.inference_mode():
        segments = model.diarize(audio=[args.audio], batch_size=1)
    t_diar = time.time() - t1

    raw = [parse_segment(s) for s in segments[0]]
    result = build_result(
        raw, pipeline=args.model, audio=args.audio, duration_s=sf.info(args.audio).duration,
        device=str(device), params={"streaming": STREAMING, "max_speakers": MAX_SPEAKERS},
        load_s=t_load, diarize_s=t_diar,
        gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
