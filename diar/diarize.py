"""Diarización con pyannote Community-1 -> JSON con tramos por hablante.

Guarda la diarización normal (con solapes) y la exclusiva (un hablante a la vez, la que
pyannote recomienda para unir con transcripción), más los centroides de cada hablante
para identificar voces registradas.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook

from voices import load_voiceprints, match_speakers

DEFAULT_PIPELINE = "pyannote/speaker-diarization-community-1"



def classic_cuda_allocator() -> None:
    """Asignador clásico de PyTorch aunque la variable de entorno no llegue o cambie de nombre:
    expandable_segments falla en WSL2 ("CUDA driver error: device not ready"). Ver asr/asr.py."""
    conf = (os.getenv("PYTORCH_ALLOC_CONF") or os.getenv("PYTORCH_CUDA_ALLOC_CONF") or "").lower()
    if "expandable_segments:true" not in conf:
        try:
            torch.cuda.memory._set_allocator_settings("expandable_segments:False")
        except Exception as e:  # API interna: si no existe, queda la variable de entorno
            print(f"(no se pudo fijar el asignador: {e})", file=sys.stderr)


def load_pipeline(name: str) -> tuple[Pipeline, torch.device]:
    pipeline = Pipeline.from_pretrained(name, token=os.getenv("HF_TOKEN") or None)
    if pipeline is None:
        sys.exit(f"No se pudo cargar {name}. Revisa HF_TOKEN y que aceptaste las condiciones "
                 f"en https://huggingface.co/{name}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        threads = int(os.getenv("CPU_THREADS", "0") or 0)
        if threads > 0:
            torch.set_num_threads(threads)
        print(f"Ejecutando en CPU con {torch.get_num_threads()} hilos.", file=sys.stderr)
    else:
        classic_cuda_allocator()
    pipeline.to(device)
    return pipeline, device


def run_pipeline(pipeline: Pipeline, audio: str, **kwargs):
    # Se carga el audio en memoria (más rápido y evita depender del decodificador del contenedor)
    data, sr = sf.read(audio, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T.copy())
    with ProgressHook() as hook:
        return pipeline({"waveform": waveform, "sample_rate": sr}, hook=hook, **kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio", required=True, help="WAV 16 kHz mono (salida de prep)")
    ap.add_argument("--out", required=True, help="Ruta del JSON de salida")
    ap.add_argument("--pipeline", default=os.getenv("DIAR_PIPELINE", DEFAULT_PIPELINE))
    ap.add_argument("--num-speakers", type=int, help="Número exacto (solo si es seguro)")
    ap.add_argument("--min-speakers", type=int)
    ap.add_argument("--max-speakers", type=int)
    ap.add_argument("--voiceprints", default=os.getenv("VOICEPRINTS", "/voices/voiceprints.json"),
                    help="Huellas registradas con enroll.py (opcional)")
    ap.add_argument("--threshold", type=float, default=float(os.getenv("VOICE_THRESHOLD", "0.5")),
                    help="Similitud coseno mínima para identificar una voz registrada")
    args = ap.parse_args()

    kwargs = {k: v for k, v in {"num_speakers": args.num_speakers, "min_speakers": args.min_speakers,
                                "max_speakers": args.max_speakers}.items() if v}

    t0 = time.time()
    pipeline, device = load_pipeline(args.pipeline)
    t_load = time.time() - t0

    t1 = time.time()
    output = run_pipeline(pipeline, args.audio, **kwargs)
    t_diar = time.time() - t1

    serialized = output.serialize()
    labels = list(output.speaker_diarization.labels())
    centroids = output.speaker_embeddings

    talk = {lab: 0.0 for lab in labels}
    for t in serialized["exclusive_diarization"]:
        talk[t["speaker"]] += t["end"] - t["start"]

    identified, similarity = match_speakers(labels, centroids, load_voiceprints(args.voiceprints),
                                            args.threshold)
    duration = sf.info(args.audio).duration

    result = {
        "pipeline": args.pipeline,
        "audio": args.audio,
        "duration_s": round(duration, 2),
        "device": str(device),
        "params": kwargs,
        "load_s": round(t_load, 1),
        "diarize_s": round(t_diar, 1),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device.type == "cuda" else None,
        "speakers": labels,
        "talk_time_s": {k: round(v, 1) for k, v in talk.items()},
        "identified": identified,
        "voice_threshold": args.threshold,
        "similarity": similarity,
        "turns": serialized["diarization"],
        "exclusive_turns": serialized["exclusive_diarization"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if centroids is not None:
        np.savez(out.with_suffix(".npz"), labels=np.array(labels), centroids=centroids)

    print(f"Diarización lista: {len(labels)} hablantes, {len(result['exclusive_turns'])} tramos "
          f"en {t_diar:.0f}s, pico GPU {result['gpu_peak_gb']} GB -> {out}")
    for lab in labels:
        who = identified.get(lab)
        tag = f"  = {who['name']} ({who['score']})" if who else ""
        print(f"  {lab}: {talk[lab]/60:5.1f} min{tag}")


if __name__ == "__main__":
    main()
