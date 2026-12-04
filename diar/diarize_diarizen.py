"""Diarización con DiariZen (BUT, WavLM + Conformer sobre pyannote 3.x) -> mismo JSON que diarize.py.

Modelo por defecto: BUT-FIT/diarizen-wavlm-large-s80-md-v2. Pesos con licencia CC BY-NC 4.0
(uso no comercial); el código es MIT. Corre en su propia imagen (Dockerfile.diarizen) porque trae
un fork de pyannote 3.x que choca con pyannote 4 de la imagen diar.
Sin identificación de voces registradas: devuelve SPEAKER_XX (ver turns.build_result).
"""
import argparse
import os
import sys
import time

import soundfile as sf
import torch

from turns import build_result, write_result

DEFAULT_MODEL = "BUT-FIT/diarizen-wavlm-large-s80-md-v2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--model", default=os.getenv("DIARIZEN_MODEL", DEFAULT_MODEL))
    ap.add_argument("--num-speakers", type=int, help="Número exacto (solo si es seguro)")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
        threads = int(os.getenv("CPU_THREADS", "0") or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        print(f"Ejecutando en CPU con {torch.get_num_threads()} hilos.", file=sys.stderr)

    from diarizen.pipelines.inference import DiariZenPipeline

    t0 = time.time()
    # Descarga a HF_HOME (/models/hf); con HF_HUB_OFFLINE=1 usa solo lo ya descargado.
    pipeline = DiariZenPipeline.from_pretrained(args.model)
    t_load = time.time() - t0

    # DiariZen no recibe el número de hablantes en la llamada: lo lee de config.toml
    # (min 1, max 20) y lo guarda en estos atributos, que __call__ usa al agrupar.
    lo = args.num_speakers or args.min_speakers
    hi = args.num_speakers or args.max_speakers
    if lo:
        pipeline.min_speakers = lo
    if hi:
        pipeline.max_speakers = hi
    params = {"min_speakers": pipeline.min_speakers, "max_speakers": pipeline.max_speakers}

    t1 = time.time()
    with torch.inference_mode():
        annotation = pipeline(args.audio, sess_name="audio")
    t_diar = time.time() - t1

    raw = [{"start": seg.start, "end": seg.end, "speaker": str(label)}
           for seg, _, label in annotation.itertracks(yield_label=True)]
    result = build_result(
        raw, pipeline=args.model, audio=args.audio, duration_s=sf.info(args.audio).duration,
        device=device, params=params, load_s=t_load, diarize_s=t_diar,
        gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
    )
    write_result(result, args.out)


if __name__ == "__main__":
    main()
